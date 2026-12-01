#!/usr/bin/env python
"""Train one Vietnamese sentiment run, selecting only on development data."""
import argparse
import json
import os
from pathlib import Path
import time

# Importing the shared helpers first selects the repository's PEFT fork.
from src.project_train import PinnedTrainer, make_adapter_config, make_optimizer, positive_int, sha_revision

import peft
import torch
from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from peft.utils import load_peft_weights
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, TrainingArguments, set_seed

from extended_benmark.data import DATASETS, compute_metrics, prepare_data
from src.project_artifacts import seal_selection

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "phobert-base": "vinai/phobert-base",
    "phobert-base-v2": "vinai/phobert-base-v2",
    "xlm-roberta-base": "FacebookAI/xlm-roberta-base",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--method", required=True, choices=("lora", "melora"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-revision", required=True, type=sha_revision)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=4)
    parser.add_argument("--max-length", type=positive_int, default=128)
    parser.add_argument('--precision',choices=('fp16','fp32'),default='fp16')
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    args = parser.parse_args()
    if not 0 < args.epochs < float("inf") or not 0 < args.learning_rate < float("inf"):
        parser.error("epochs and learning rate must be finite and positive")
    return args


def save_selected_adapter(trainer, output):
    """Save the selected adapter and classification head and verify its state."""
    path = output / "best_adapter"
    trainer.save_model(str(path))
    saved = load_peft_weights(str(path), device="cpu")
    selected = load_peft_weights(trainer.state.best_model_checkpoint, device="cpu")
    if saved.keys() != selected.keys() or any(not torch.equal(saved[k], selected[k]) for k in saved):
        raise RuntimeError("Saved adapter/head differs from the selected checkpoint")
    result = set_peft_model_state_dict(trainer.model, saved)
    trainable = {name for name, parameter in trainer.model.named_parameters() if parameter.requires_grad}
    if trainable.intersection(result.missing_keys) or result.unexpected_keys:
        raise RuntimeError("Saved adapter/head cannot be loaded into the model")
    restored = get_peft_model_state_dict(trainer.model)
    if restored.keys() != saved.keys() or any(
        not torch.equal(restored[k].detach().cpu(), saved[k].detach().cpu()) for k in saved
    ):
        raise RuntimeError("Saved adapter/head failed state round-trip")
    trainer.save_state()
    selection = {
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "metric": "macro_f1",
        "global_step": trainer.state.global_step,
        "actual_epochs": trainer.state.epoch,
    }
    seal_selection(output,selection)


def main():
    args = parse_args()
    if args.precision=='fp16' and not torch.cuda.is_available():
        raise RuntimeError('FP16 runs require CUDA; use --precision fp32 for an explicit CPU smoke')
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This runner supports one process only")
    if torch.cuda.device_count()>1:
        raise RuntimeError('Select exactly one visible GPU using CUDA_VISIBLE_DEVICES before running')
    if not Path(peft.__file__).resolve().is_relative_to((ROOT / "src" / "peft-0.5.0" / "src").resolve()):
        raise RuntimeError(f"Expected the repository PEFT fork, got {peft.__file__}")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model_id = MODELS[args.model]
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.model_revision)
    train, dev, _test, data_metadata = prepare_data(
        args.dataset, model_id, tokenizer, output, split_seed=args.split_seed, max_length=args.max_length
    )
    set_seed(args.seed)
    base = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=args.model_revision, num_labels=DATASETS[args.dataset]["num_labels"]
    )
    model = get_peft_model(base, make_adapter_config(args.method))
    optimizer, counts, groups = make_optimizer(model, args.learning_rate)
    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"), seed=args.seed, data_seed=args.seed,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        learning_rate=args.learning_rate, warmup_ratio=0.06, max_grad_norm=1.0,
        evaluation_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True,
        save_safetensors=False, logging_steps=10, report_to=[],
        fp16=args.precision=='fp16',save_total_limit=2,
    )
    config = {
        **vars(args), "model_id": model_id, "dataset_spec": DATASETS[args.dataset],
        "peft_source": str(Path(peft.__file__).resolve()),
        "adapter": {"rank_per_block": 8, "blocks": 2 if args.method == "melora" else 1,
                    "alpha": 16, "dropout": 0.05, "targets": ["query", "value"]},
        "primary_metric": "macro_f1", "parameter_counts": counts, "optimizer_groups": groups,
        "optimizer": "torch.optim.AdamW", "data": data_metadata,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps * max(1, training_args.n_gpu),
        "runtime": {"device": str(training_args.device), "torch": torch.__version__,
                    "precision":args.precision,
                    "cuda_runtime": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(training_args.device) if training_args.device.type == "cuda" else None},
    }
    config_path = output / "resolved_config.json"
    config_path.write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    trainer = PinnedTrainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=dev,
        tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics, optimizers=(optimizer, None),
    )
    if training_args.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    train_result = trainer.train()
    if training_args.device.type == "cuda":
        torch.cuda.synchronize()
    training_seconds = time.perf_counter() - train_started
    config["actual_epochs"] = trainer.state.epoch
    config["global_step"] = trainer.state.global_step
    config["runtime"].update({
        "training_seconds": training_seconds, "total_seconds": time.perf_counter() - started,
        "training_metrics": train_result.metrics,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if training_args.device.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if training_args.device.type == "cuda" else None,
    })
    config_path.write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    save_selected_adapter(trainer, output)


if __name__ == "__main__":
    main()
