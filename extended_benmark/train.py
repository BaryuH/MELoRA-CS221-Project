#!/usr/bin/env python
"""Train one Vietnamese sentiment run, selecting only on development data."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

# Importing the shared helpers first selects the repository's PEFT fork.
from src.project_train import (
    PinnedTrainer,
    ROOT,
    SafetyAndHistoryCallback,
    check_runtime_environment,
    collect_provenance,
    head_checksum,
    make_adapter_config,
    make_optimizer,
    positive_int,
    resolve_resume_checkpoint,
    save_selected_adapter,
    sha_revision,
    validate_max_length_for_model,
)

import peft
import torch
from peft import get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)

from extended_benmark.data import DATASETS, compute_metrics, prepare_data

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
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--max-steps", type=positive_int)
    parser.add_argument("--max-train-samples", type=positive_int, default=None)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=4)
    parser.add_argument("--max-length", type=positive_int, default=256)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--rank", type=positive_int, default=8, help="LoRA rank R or MELoRA mini-rank k per block")
    parser.add_argument("--num-blocks", type=positive_int, default=None, help="Number of MELoRA mini-adapters n")
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Path to a Trainer checkpoint directory or 'auto' to resume the latest checkpoint in --output-dir",
    )
    args = parser.parse_args()
    if args.num_blocks is None:
        args.num_blocks = 1 if args.method == "lora" else 2
    elif args.method == "lora" and args.num_blocks != 1:
        parser.error("--num-blocks must be 1 when --method is lora")
    if not all(math.isfinite(x) and x > 0 for x in (args.epochs, args.learning_rate, args.lora_alpha)):
        parser.error("epochs, learning rate, and lora-alpha must be finite and positive")
    if not (0.0 <= args.lora_dropout < 1.0):
        parser.error("lora-dropout must be in [0.0, 1.0)")
    try:
        validate_max_length_for_model(MODELS[args.model], args.max_length)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    precision = getattr(args, "precision", "fp16")
    check_runtime_environment(precision)
    model_id = MODELS[args.model]
    validate_max_length_for_model(model_id, args.max_length)
    output = Path(args.output_dir).resolve()
    resume_ckpt = resolve_resume_checkpoint(output, getattr(args, "resume_from_checkpoint", None))

    rank = getattr(args, "rank", 8)
    blocks = getattr(args, "num_blocks", 2 if args.method == "melora" else 1)
    lora_alpha = getattr(args, "lora_alpha", 16)
    lora_dropout = getattr(args, "lora_dropout", 0.05)
    max_train_samples = getattr(args, "max_train_samples", None)

    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.model_revision)
    train, dev, _test, data_metadata = prepare_data(
        args.dataset,
        model_id,
        tokenizer,
        output,
        split_seed=args.split_seed,
        max_length=args.max_length,
        max_train_samples=max_train_samples,
        tokenize_splits=("train", "dev"),
    )
    set_seed(args.seed)
    base = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=args.model_revision, num_labels=DATASETS[args.dataset]["num_labels"]
    )
    initial_head_sha256 = head_checksum(base)
    adapter_cfg = make_adapter_config(
        args.method, rank=rank, num_blocks=blocks, lora_alpha=lora_alpha, lora_dropout=lora_dropout
    )
    model = get_peft_model(base, adapter_cfg)
    optimizer, counts, groups = make_optimizer(model, args.learning_rate)
    use_fp16 = precision == "fp16"
    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        learning_rate=args.learning_rate,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_safetensors=False,
        logging_steps=10,
        report_to=[],
        fp16=use_fp16,
        save_total_limit=2,
    )
    provenance = collect_provenance(ROOT)
    config = {
        **vars(args),
        "model_id": model_id,
        "dataset_spec": DATASETS[args.dataset],
        "peft_source": str(Path(peft.__file__).resolve()),
        "provenance": provenance,
        "started_at": started_at,
        "resumed_from": resume_ckpt,
        "head_init_sha256": initial_head_sha256,
        "adapter": {
            "rank": rank,
            "rank_per_block": rank,
            "blocks": blocks,
            "max_rank_bound": rank * blocks,
            "alpha": lora_alpha,
            "effective_scaling": lora_alpha / rank,
            "dropout": lora_dropout,
            "targets": ["query", "value"],
        },
        "primary_metric": "macro_f1",
        "parameter_counts": counts,
        "optimizer_groups": groups,
        "optimizer": "torch.optim.AdamW",
        "data": data_metadata,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps * max(1, training_args.n_gpu),
        "runtime": {
            "device": str(training_args.device),
            "torch": torch.__version__,
            "precision": precision,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(training_args.device) if training_args.device.type == "cuda" else None,
        },
    }
    config_path = output / "resolved_config.json"
    config_path.write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if use_fp16 else None)
    trainer = PinnedTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=dev,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),
        callbacks=[SafetyAndHistoryCallback(output / "history.jsonl")],
    )
    if training_args.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    if training_args.device.type == "cuda":
        torch.cuda.synchronize()
    training_seconds = time.perf_counter() - train_started
    optimization_seconds = max(0.0, training_seconds - trainer.internal_eval_seconds)
    config["ended_at"] = datetime.now(timezone.utc).isoformat()
    config["actual_epochs"] = trainer.state.epoch
    config["global_step"] = trainer.state.global_step
    config["runtime"].update(
        {
            "training_seconds": training_seconds,
            "optimization_seconds": optimization_seconds,
            "internal_eval_seconds": trainer.internal_eval_seconds,
            "total_seconds": time.perf_counter() - started,
            "measurement_scope": "trainer.train() split into optimization_seconds and internal_eval_seconds",
            "training_metrics": train_result.metrics,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if training_args.device.type == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if training_args.device.type == "cuda" else None,
        }
    )
    config_path.write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    save_selected_adapter(trainer, output, "macro_f1", extra_selection={"actual_epochs": trainer.state.epoch})


if __name__ == "__main__":
    main()
