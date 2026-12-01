#!/usr/bin/env python
"""Train one pinned LoRA or MELoRA GLUE run using internal dev only."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "peft-0.5.0" / "src"))

import peft
import torch
from peft import LoraConfig, MELoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from peft.utils import load_peft_weights
from peft.utils.other import ModulesToSaveWrapper
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from src.project_data import compute_metrics, prepare_data
from src.project_artifacts import seal_selection

MODEL = "FacebookAI/roberta-base"
PRIMARY_METRICS = {"sst2": "accuracy", "mrpc": "accuracy", "stsb": "pearson", "cola": "matthews_correlation"}
TASK_DEFAULTS = {'sst2':(60,128,5e-4),'mrpc':(30,128,4e-4),'stsb':(40,128,4e-4),'cola':(80,64,4e-4)}


def sha_revision(value):
    if not re.fullmatch(r"[0-9a-fA-F]{40}", value):
        raise argparse.ArgumentTypeError("revision must be a full 40-character commit SHA")
    return value.lower()


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=PRIMARY_METRICS)
    parser.add_argument("--method", required=True, choices=("lora", "melora"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-revision", required=True, type=sha_revision)
    parser.add_argument("--dataset-revision", required=True, type=sha_revision)
    parser.add_argument("--max-steps", type=positive_int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--max-length", type=positive_int, default=256)
    parser.add_argument('--precision',choices=('fp16','fp32'),default='fp16')
    parser.add_argument("--learning-rate", type=float, default=None)
    args = parser.parse_args()
    epochs,effective_batch,lr=TASK_DEFAULTS[args.task]
    if args.epochs is None: args.epochs=epochs
    if args.learning_rate is None: args.learning_rate=lr
    if args.gradient_accumulation_steps is None:
        if effective_batch%args.batch_size:
            parser.error('batch-size must divide the task effective batch, or set gradient-accumulation-steps explicitly')
        args.gradient_accumulation_steps=effective_batch//args.batch_size
    if not all(math.isfinite(x) and x>0 for x in (args.epochs,args.learning_rate)):
        parser.error("epochs and learning rate must be finite and positive")
    return args


def make_optimizer(model, learning_rate):
    # The fork leaves the unused original classifier trainable when wrapping it.
    wrappers = [module for module in model.modules() if isinstance(module, ModulesToSaveWrapper)]
    if not wrappers:
        raise RuntimeError("PEFT did not wrap a classification head")
    for wrapper in wrappers:
        wrapper.original_module.requires_grad_(False)
        for name, module in wrapper.modules_to_save.items():
            module.requires_grad_(name == wrapper.active_adapter)

    groups = {}
    counts = {"adapter": 0, "head": 0, "other": 0, "total": 0, "all": 0}
    for name, parameter in model.named_parameters():
        counts["all"] += parameter.numel()
        if not parameter.requires_grad:
            continue
        kind = "head" if ".modules_to_save." in name else "adapter" if "lora_" in name else "other"
        counts[kind] += parameter.numel()
        counts["total"] += parameter.numel()
        decay = 0.1 if parameter.ndim >= 2 else 0.0
        key = (kind, decay)
        if key not in groups:
            groups[key] = {"params": [], "names": [], "lr": learning_rate * (0.5 if kind == "head" else 1.0), "weight_decay": decay}
        groups[key]["params"].append(parameter)
        groups[key]["names"].append(name)
    if not counts["adapter"] or not counts["head"] or counts["other"]:
        raise RuntimeError(f"Unexpected trainable parameters: {counts}")
    optimizer_groups, group_metadata = [], []
    for (kind, _), group in groups.items():
        group_metadata.append({"kind": kind, "lr": group["lr"], "weight_decay": group["weight_decay"],
                               "parameter_count": sum(p.numel() for p in group["params"]), "parameters": group["names"]})
        optimizer_groups.append({key: value for key, value in group.items() if key != "names"})
    return torch.optim.AdamW(optimizer_groups, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8), counts, group_metadata


class PinnedTrainer(Trainer):
    def _load_best_model(self):
        # Transformers 4.31 calls load_adapter on an existing adapter. Load the
        # fork's checkpoint directly instead, and ensure all trainable keys load.
        checkpoint = self.state.best_model_checkpoint
        if checkpoint is None:
            raise RuntimeError("No internal-dev best checkpoint was saved")
        state = load_peft_weights(checkpoint, device="cpu")
        result = set_peft_model_state_dict(self.model, state)
        trainable = {name for name, param in self.model.named_parameters() if param.requires_grad}
        missing = trainable.intersection(result.missing_keys)
        if missing or result.unexpected_keys:
            raise RuntimeError(f"Invalid adapter checkpoint: missing trainable={sorted(missing)}, unexpected={result.unexpected_keys}")
        restored = get_peft_model_state_dict(self.model)
        if restored.keys() != state.keys() or any(
            not torch.equal(restored[key].detach().cpu(), value.detach().cpu()) for key, value in state.items()
        ):
            raise RuntimeError("Best checkpoint adapter/head did not round-trip exactly")


def make_adapter_config(method):
    common = dict(target_modules=["query", "value"], lora_dropout=0.05, bias="none", task_type=TaskType.SEQ_CLS)
    if method == "lora":
        return LoraConfig(r=8, lora_alpha=16, **common)
    return MELoraConfig(r=[8, 8], lora_alpha=[16, 16], mode="me", **common)


def save_selected_adapter(trainer, output, task):
    trainer.save_model(str(output / "best_adapter"))
    saved = load_peft_weights(str(output / "best_adapter"), device="cpu")
    selected = load_peft_weights(trainer.state.best_model_checkpoint, device="cpu")
    if saved.keys() != selected.keys() or any(not torch.equal(saved[key], value) for key, value in selected.items()):
        raise RuntimeError("Saved adapter/head differs from the selected checkpoint")
    trainer.save_state()
    selection = {
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "metric": PRIMARY_METRICS[task],
        "global_step": trainer.state.global_step,
    }
    seal_selection(output,selection)


def main():
    args = parse_args()
    if args.precision=='fp16' and not torch.cuda.is_available():
        raise RuntimeError('FP16 main runs require CUDA; use --precision fp32 only for an explicit CPU smoke')
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This runner supports one process only")
    if torch.cuda.device_count()>1:
        raise RuntimeError('Select exactly one visible GPU using CUDA_VISIBLE_DEVICES before running')
    if not Path(peft.__file__).resolve().is_relative_to((ROOT / "src" / "peft-0.5.0" / "src").resolve()):
        raise RuntimeError(f"Expected the repository PEFT fork, got {peft.__file__}")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.model_revision)
    train, dev, _final, data_metadata = prepare_data(
        args.task, tokenizer, args.split_seed, str(output), args.max_length, dataset_revision=args.dataset_revision
    )
    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=args.model_revision, num_labels=1 if args.task == "stsb" else 2,
        finetuning_task=args.task,
    )
    model = get_peft_model(model, make_adapter_config(args.method))
    learning_rate = args.learning_rate if args.learning_rate is not None else (5e-4 if args.task == "sst2" else 4e-4)
    optimizer, counts, groups = make_optimizer(model, learning_rate)
    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"), seed=args.seed, data_seed=args.seed,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        learning_rate=learning_rate, warmup_ratio=0.06, max_grad_norm=1.0,
        evaluation_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model=PRIMARY_METRICS[args.task], greater_is_better=True,
        save_safetensors=False, logging_steps=10, report_to=[],
        fp16=args.precision=='fp16',save_total_limit=2,
    )
    config_metadata = {
        **vars(args),
        "model": MODEL,
        "peft_source": str(Path(peft.__file__).resolve()),
        "adapter": {
            "rank": 8, "blocks": 2 if args.method == "melora" else 1,
            "alpha": 16, "dropout": 0.05, "targets": ["query", "value"],
        },
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps * max(1, training_args.n_gpu),
        "primary_metric": PRIMARY_METRICS[args.task],
        "learning_rate": learning_rate,
        "optimizer": "torch.optim.AdamW",
        "parameter_counts": counts,
        "optimizer_groups": groups,
        "runtime": {
            "device": str(training_args.device), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(training_args.device) if training_args.device.type == "cuda" else None,
        },
        "data": data_metadata,
    }
    (output / "resolved_config.json").write_text(json.dumps(config_metadata, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"runtime": config_metadata["runtime"], "parameter_counts": counts, "optimizer_groups": groups}, indent=2), flush=True)
    trainer = PinnedTrainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=dev,
        tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda prediction: compute_metrics(args.task, prediction),
        optimizers=(optimizer, None),
    )
    if training_args.device.type=='cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    result=trainer.train()
    if training_args.device.type=='cuda': torch.cuda.synchronize()
    config_metadata['global_step']=trainer.state.global_step
    config_metadata['actual_epochs']=trainer.state.epoch
    config_metadata['runtime'].update(training_seconds=time.perf_counter()-started,training_metrics=result.metrics,
        precision=args.precision,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if training_args.device.type=='cuda' else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if training_args.device.type=='cuda' else None)
    (output/'resolved_config.json').write_text(json.dumps(config_metadata,indent=2,default=str)+'\n',encoding='utf-8')
    save_selected_adapter(trainer, output, args.task)


if __name__ == "__main__":
    main()
