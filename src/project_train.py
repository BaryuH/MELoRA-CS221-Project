#!/usr/bin/env python
"""Train one pinned LoRA or MELoRA GLUE run using internal dev only."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "peft-0.5.0" / "src"))

import peft
import torch
from peft import (
    LoraConfig,
    MELoraConfig,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.utils import load_peft_weights
from peft.utils.other import ModulesToSaveWrapper
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from src.project_artifacts import seal_selection
from src.project_data import compute_metrics, prepare_data

MODEL = "FacebookAI/roberta-base"
GLUE_MODELS = ("FacebookAI/roberta-base", "FacebookAI/xlm-roberta-base")
PRIMARY_METRICS = {"sst2": "accuracy", "mrpc": "accuracy", "stsb": "pearson", "cola": "matthews_correlation"}
# Paper (MELoRA Table 7, RoBERTa-base) budget: epochs / effective batch / adapter LR per task; override via --epochs.
TASK_DEFAULTS = {"sst2": (60, 128, 5e-4), "mrpc": (30, 128, 4e-4), "stsb": (40, 128, 4e-4), "cola": (80, 64, 4e-4)}
MODEL_MAX_LENGTHS = {
    "FacebookAI/roberta-base": 512,
    "FacebookAI/xlm-roberta-base": 512,
    "vinai/phobert-base": 256,
    "vinai/phobert-base-v2": 256,
}
TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "scikit-learn",
    "scipy",
    "numpy",
    "safetensors",
    "pyvi",
)


def sha_revision(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", value):
        raise argparse.ArgumentTypeError("revision must be a full 40-character commit SHA")
    return value.lower()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def validate_max_length_for_model(model_id: str, max_length: int) -> None:
    limit = MODEL_MAX_LENGTHS.get(model_id)
    if limit is not None and max_length > limit:
        raise ValueError(
            f"max_length={max_length} exceeds the maximum supported sequence length ({limit}) for {model_id}"
        )


def check_runtime_environment(precision: str) -> None:
    if precision == "fp16" and not torch.cuda.is_available():
        raise RuntimeError("FP16 runs require CUDA; use --precision fp32 only for an explicit CPU smoke")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This runner supports one process only")
    if torch.cuda.device_count() > 1:
        raise RuntimeError("Select exactly one visible GPU using CUDA_VISIBLE_DEVICES before running")
    if not Path(peft.__file__).resolve().is_relative_to((ROOT / "src" / "peft-0.5.0" / "src").resolve()):
        raise RuntimeError(f"Expected the repository PEFT fork, got {peft.__file__}")


def collect_provenance(repo_root: Path = ROOT) -> dict:
    commit = None
    dirty = None
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(status)
    except (OSError, subprocess.SubprocessError):
        pass
    packages = {"peft": getattr(peft, "__version__", None)}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = pkg_version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "project_commit": commit,
        "git_dirty": dirty,
        "python_version": sys.version.split()[0],
        "package_versions": packages,
    }


def head_checksum(model) -> Optional[str]:
    digest = hashlib.sha256()
    matched = False
    for name, param in sorted(model.named_parameters()):
        if any(token in name for token in ("classifier", "score")):
            matched = True
            tensor = param.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest() if matched else None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=PRIMARY_METRICS)
    parser.add_argument("--method", required=True, choices=("lora", "melora"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", choices=GLUE_MODELS, default=MODEL, help="Backbone; default is the paper's RoBERTa-base")
    parser.add_argument("--model-revision", required=True, type=sha_revision)
    parser.add_argument("--dataset-revision", required=True, type=sha_revision)
    parser.add_argument("--max-steps", type=positive_int, default=None)
    parser.add_argument("--max-train-samples", type=positive_int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--max-length", type=positive_int, default=256)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--learning-rate", type=float, default=None)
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
    epochs, effective_batch, lr = TASK_DEFAULTS[args.task]
    if args.epochs is None:
        args.epochs = epochs
    if args.learning_rate is None:
        args.learning_rate = lr
    if args.num_blocks is None:
        args.num_blocks = 1 if args.method == "lora" else 2
    elif args.method == "lora" and args.num_blocks != 1:
        parser.error("--num-blocks must be 1 when --method is lora")
    if args.gradient_accumulation_steps is None:
        if effective_batch % args.batch_size:
            parser.error("batch-size must divide the task effective batch, or set gradient-accumulation-steps explicitly")
        args.gradient_accumulation_steps = effective_batch // args.batch_size
    if not all(math.isfinite(x) and x > 0 for x in (args.epochs, args.learning_rate, args.lora_alpha)):
        parser.error("epochs, learning rate, and lora-alpha must be finite and positive")
    if not (0.0 <= args.lora_dropout < 1.0):
        parser.error("lora-dropout must be in [0.0, 1.0)")
    try:
        validate_max_length_for_model(args.model, args.max_length)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def make_optimizer(model, learning_rate: float):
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
            groups[key] = {
                "params": [],
                "names": [],
                "lr": learning_rate * (0.5 if kind == "head" else 1.0),
                "weight_decay": decay,
            }
        groups[key]["params"].append(parameter)
        groups[key]["names"].append(name)
    if not counts["adapter"] or not counts["head"] or counts["other"]:
        raise RuntimeError(f"Unexpected trainable parameters: {counts}")
    optimizer_groups, group_metadata = [], []
    for (kind, _), group in groups.items():
        group_metadata.append(
            {
                "kind": kind,
                "lr": group["lr"],
                "weight_decay": group["weight_decay"],
                "parameter_count": sum(p.numel() for p in group["params"]),
                "parameters": group["names"],
            }
        )
        optimizer_groups.append({key: value for key, value in group.items() if key != "names"})
    return torch.optim.AdamW(optimizer_groups, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8), counts, group_metadata


def load_and_verify_adapter_into_model(model, checkpoint_dir) -> None:
    state = load_peft_weights(str(checkpoint_dir), device="cpu")
    result = set_peft_model_state_dict(model, state)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    missing = trainable.intersection(result.missing_keys)
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Invalid adapter checkpoint: missing trainable={sorted(missing)}, unexpected={result.unexpected_keys}"
        )
    restored = get_peft_model_state_dict(model)
    if restored.keys() != state.keys() or any(
        not torch.equal(restored[key].detach().cpu(), value.detach().cpu()) for key, value in state.items()
    ):
        raise RuntimeError("Adapter/head checkpoint did not round-trip exactly")


def verify_eval_peft_model(model, adapter_dir) -> None:
    expected = load_peft_weights(str(adapter_dir), device="cpu")
    actual = get_peft_model_state_dict(model)
    # Exclude frozen original_module randomly initialized on fresh base model; check all active adapter + saved head keys.
    active_keys = {k for k in expected if "original_module" not in k}
    actual_active_keys = {k for k in actual if "original_module" not in k}
    if not active_keys or active_keys != actual_active_keys:
        raise RuntimeError(
            f"Loaded evaluation adapter keys mismatch: expected {sorted(active_keys)}, got {sorted(actual_active_keys)}"
        )
    for key in active_keys:
        if not torch.equal(actual[key].detach().cpu(), expected[key].detach().cpu()):
            raise RuntimeError(f"Loaded evaluation parameter {key!r} differs from saved checkpoint")


class SafetyAndHistoryCallback(TrainerCallback):
    """Fail fast on NaN/Inf training loss and persist structured step/epoch logs."""

    def __init__(self, history_path: Path):
        self.history_path = history_path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        for key in ("loss", "eval_loss", "grad_norm"):
            if key in logs and logs[key] is not None:
                val = float(logs[key])
                if not math.isfinite(val):
                    raise RuntimeError(f"Non-finite {key}={logs[key]!r} detected at step {state.global_step}")
        entry = {"step": state.global_step, "epoch": state.epoch, **logs}
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


class PinnedTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.internal_eval_seconds = 0.0

    def evaluate(self, *args, **kwargs):
        if self.args.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            return super().evaluate(*args, **kwargs)
        finally:
            if self.args.device.type == "cuda":
                torch.cuda.synchronize()
            self.internal_eval_seconds += time.perf_counter() - started

    def _load_best_model(self):
        checkpoint = self.state.best_model_checkpoint
        if checkpoint is None:
            raise RuntimeError("No internal-dev best checkpoint was saved")
        load_and_verify_adapter_into_model(self.model, checkpoint)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        target = self.model if model is None else model
        load_and_verify_adapter_into_model(target, resume_from_checkpoint)


def make_adapter_config(
    method: str,
    rank: int = 8,
    num_blocks: Optional[int] = None,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
):
    targets = list(target_modules) if target_modules is not None else ["query", "value"]
    common = dict(target_modules=targets, lora_dropout=lora_dropout, bias="none", task_type=TaskType.SEQ_CLS)
    if method == "lora":
        if num_blocks not in (None, 1):
            raise ValueError("LoRA supports num_blocks=1 only")
        return LoraConfig(r=rank, lora_alpha=lora_alpha, **common)
    blocks = 2 if num_blocks is None else num_blocks
    return MELoraConfig(r=[rank] * blocks, lora_alpha=[lora_alpha] * blocks, mode="me", **common)


def resolve_resume_checkpoint(output: Path, resume_arg: Optional[str]) -> Optional[str]:
    if resume_arg is None:
        output.mkdir(parents=True, exist_ok=False)
        return None
    if (output / "selection.json").exists():
        raise FileExistsError(f"Run at {output} is already completed and sealed; refusing to overwrite")
    output.mkdir(parents=True, exist_ok=True)
    if resume_arg == "auto":
        ckpt_root = output / "checkpoints"
        last = get_last_checkpoint(str(ckpt_root)) if ckpt_root.is_dir() else None
        if last is None:
            raise FileNotFoundError(f"No checkpoint found under {ckpt_root} for --resume-from-checkpoint auto")
        return last
    ckpt_path = Path(resume_arg).resolve()
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Resume checkpoint directory does not exist: {ckpt_path}")
    return str(ckpt_path)


def extract_checkpoint_step(checkpoint_path: Optional[str]) -> Optional[int]:
    if not checkpoint_path:
        return None
    match = re.search(r"checkpoint-(\d+)$", Path(checkpoint_path).name)
    return int(match.group(1)) if match else None


def save_selected_adapter(trainer: PinnedTrainer, output: Path, primary_metric: str, extra_selection: Optional[dict] = None):
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "No internal-dev best checkpoint was saved (ensure training runs at least one evaluation epoch/step)"
        )
    best_path = output / "best_adapter"
    trainer.save_model(str(best_path))
    saved = load_peft_weights(str(best_path), device="cpu")
    selected = load_peft_weights(trainer.state.best_model_checkpoint, device="cpu")
    if saved.keys() != selected.keys() or any(not torch.equal(saved[key], value) for key, value in selected.items()):
        raise RuntimeError("Saved adapter/head differs from the selected checkpoint")
    load_and_verify_adapter_into_model(trainer.model, best_path)
    trainer.save_state()
    last_ckpt = get_last_checkpoint(str(output / "checkpoints")) if (output / "checkpoints").is_dir() else None
    best_ckpt_rel = (
        Path(trainer.state.best_model_checkpoint).resolve().relative_to(output.resolve()).as_posix()
        if Path(trainer.state.best_model_checkpoint).resolve().is_relative_to(output.resolve())
        else str(trainer.state.best_model_checkpoint)
    )
    last_ckpt_rel = (
        Path(last_ckpt).resolve().relative_to(output.resolve()).as_posix()
        if last_ckpt and Path(last_ckpt).resolve().is_relative_to(output.resolve())
        else last_ckpt
    )
    selection = {
        "best_checkpoint": best_ckpt_rel,
        "last_checkpoint": last_ckpt_rel,
        "best_step": extract_checkpoint_step(trainer.state.best_model_checkpoint),
        "best_metric": trainer.state.best_metric,
        "metric": primary_metric,
        "global_step": trainer.state.global_step,
    }
    if extra_selection:
        selection.update(extra_selection)
    seal_selection(output, selection)


def main():
    args = parse_args()
    precision = getattr(args, "precision", "fp16")
    check_runtime_environment(precision)
    model_id = getattr(args, "model", MODEL)
    validate_max_length_for_model(model_id, args.max_length)
    output = Path(args.output_dir).resolve()
    resume_ckpt = resolve_resume_checkpoint(output, getattr(args, "resume_from_checkpoint", None))

    rank = getattr(args, "rank", 8)
    blocks = getattr(args, "num_blocks", 2 if args.method == "melora" else 1)
    lora_alpha = getattr(args, "lora_alpha", 16)
    lora_dropout = getattr(args, "lora_dropout", 0.05)
    max_train_samples = getattr(args, "max_train_samples", None)

    job_started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.model_revision)
    train, dev, _final, data_metadata = prepare_data(
        args.task,
        tokenizer,
        args.split_seed,
        str(output),
        args.max_length,
        dataset_revision=args.dataset_revision,
        max_train_samples=max_train_samples,
        tokenize_splits=("train", "dev"),
    )
    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=args.model_revision,
        num_labels=1 if args.task == "stsb" else 2,
        finetuning_task=args.task,
    )
    initial_head_sha256 = head_checksum(model)
    adapter_cfg = make_adapter_config(
        args.method, rank=rank, num_blocks=blocks, lora_alpha=lora_alpha, lora_dropout=lora_dropout
    )
    model = get_peft_model(model, adapter_cfg)
    learning_rate = args.learning_rate if args.learning_rate is not None else (5e-4 if args.task == "sst2" else 4e-4)
    optimizer, counts, groups = make_optimizer(model, learning_rate)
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
        learning_rate=learning_rate,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=PRIMARY_METRICS[args.task],
        greater_is_better=True,
        save_safetensors=False,
        logging_steps=10,
        report_to=[],
        fp16=use_fp16,
        save_total_limit=2,
    )
    provenance = collect_provenance(ROOT)
    config_metadata = {
        **vars(args),
        "model": model_id,
        "peft_source": str(Path(peft.__file__).resolve()),
        "provenance": provenance,
        "started_at": started_at,
        "resumed_from": resume_ckpt,
        "head_init_sha256": initial_head_sha256,
        "adapter": {
            "rank": rank,
            "blocks": blocks,
            "max_rank_bound": rank * blocks,
            "alpha": lora_alpha,
            "effective_scaling": lora_alpha / rank,
            "dropout": lora_dropout,
            "targets": ["query", "value"],
        },
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps * max(1, training_args.n_gpu),
        "primary_metric": PRIMARY_METRICS[args.task],
        "learning_rate": learning_rate,
        "optimizer": "torch.optim.AdamW",
        "parameter_counts": counts,
        "optimizer_groups": groups,
        "runtime": {
            "device": str(training_args.device),
            "precision": precision,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(training_args.device) if training_args.device.type == "cuda" else None,
        },
        "data": data_metadata,
    }
    (output / "resolved_config.json").write_text(
        json.dumps(config_metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"runtime": config_metadata["runtime"], "parameter_counts": counts, "optimizer_groups": groups}, indent=2
        ),
        flush=True,
    )
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if use_fp16 else None)
    trainer = PinnedTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=dev,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=lambda prediction: compute_metrics(args.task, prediction),
        optimizers=(optimizer, None),
        callbacks=[SafetyAndHistoryCallback(output / "history.jsonl")],
    )
    if training_args.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    if training_args.device.type == "cuda":
        torch.cuda.synchronize()
    training_seconds = time.perf_counter() - started
    optimization_seconds = max(0.0, training_seconds - trainer.internal_eval_seconds)
    config_metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
    config_metadata["global_step"] = trainer.state.global_step
    config_metadata["actual_epochs"] = trainer.state.epoch
    config_metadata["runtime"].update(
        training_seconds=training_seconds,
        optimization_seconds=optimization_seconds,
        internal_eval_seconds=trainer.internal_eval_seconds,
        job_seconds=time.perf_counter() - job_started,
        measurement_scope="trainer.train() split into optimization_seconds and internal_eval_seconds",
        training_metrics=result.metrics,
        precision=precision,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if training_args.device.type == "cuda" else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if training_args.device.type == "cuda" else None,
    )
    (output / "resolved_config.json").write_text(
        json.dumps(config_metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    save_selected_adapter(trainer, output, PRIMARY_METRICS[args.task])


if __name__ == "__main__":
    main()
