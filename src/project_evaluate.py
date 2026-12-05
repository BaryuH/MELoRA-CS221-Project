#!/usr/bin/env python
"""Evaluate a selected adapter once on GLUE official validation, never for tuning."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import peft
import torch
from peft import PeftModel
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.project_artifacts import evaluation_output, verify_selection
from src.project_data import compute_metrics, prepare_data
from src.project_train import MODEL, ROOT, verify_eval_peft_model


def _split_content_sha256(manifest_bytes: bytes) -> str:
    """Hash a sample manifest without HF cache fingerprints, which depend on cache files rather than content."""
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    manifest.pop("dataset_fingerprints", None)
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _verify_split_matches(run: Path, config: dict, metadata: dict) -> None:
    fresh_path = metadata.get("manifest_path")
    stored_path = run / "sample_manifest.json"
    if fresh_path is None or not stored_path.is_file():
        if metadata["manifest_sha256"] != config["data"]["manifest_sha256"]:
            raise RuntimeError("Dataset or train/dev split differs from the selected run")
        return
    stored = stored_path.read_bytes()
    if hashlib.sha256(stored).hexdigest() != config["data"]["manifest_sha256"]:
        raise RuntimeError("Stored sample_manifest.json was modified after training")
    if _split_content_sha256(Path(fresh_path).read_bytes()) != _split_content_sha256(stored):
        raise RuntimeError("Dataset or train/dev split differs from the selected run")


def _check_eval_runtime():
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This evaluator supports one process only")
    if torch.cuda.device_count() > 1:
        raise RuntimeError("Select exactly one visible GPU using CUDA_VISIBLE_DEVICES before running evaluation")
    if not Path(peft.__file__).resolve().is_relative_to((ROOT / "src" / "peft-0.5.0" / "src").resolve()):
        raise RuntimeError(f"Expected the repository PEFT fork, got {peft.__file__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    _check_eval_runtime()
    run = Path(args.run_dir).resolve()
    config, selection = verify_selection(run)
    with evaluation_output(run, "final_eval") as output:
        set_seed(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(config.get("model", MODEL), revision=config["model_revision"])
        _, _, final, metadata = prepare_data(
            config["task"],
            tokenizer,
            config["split_seed"],
            output,
            config["max_length"],
            config["dataset_revision"],
            max_train_samples=config.get("max_train_samples"),
            tokenize_splits=("final",),
        )
        _verify_split_matches(run, config, metadata)
        base = AutoModelForSequenceClassification.from_pretrained(
            config.get("model", MODEL),
            revision=config["model_revision"],
            num_labels=1 if config["task"] == "stsb" else 2,
            finetuning_task=config["task"],
        )
        model = PeftModel.from_pretrained(base, run / "best_adapter")
        verify_eval_peft_model(model, run / "best_adapter")
        model.eval()
        use_fp16 = (config.get("precision") == "fp16") and torch.cuda.is_available()
        eval_args = TrainingArguments(
            output_dir=str(output / "trainer"),
            per_device_eval_batch_size=args.batch_size,
            fp16=use_fp16,
            report_to=[],
        )
        collator = (
            DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
            if use_fp16 and tokenizer is not None
            else DataCollatorWithPadding(tokenizer)
        )
        trainer = Trainer(
            model=model,
            args=eval_args,
            tokenizer=tokenizer,
            data_collator=collator,
        )
        if eval_args.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = trainer.predict(final)
        if eval_args.device.type == "cuda":
            torch.cuda.synchronize()
        eval_seconds = time.perf_counter() - started
        metrics = compute_metrics(config["task"], result)
        metrics.update(
            selection_sha256=selection["selection_sha256"],
            evaluation_split="official_validation",
            evaluation_seconds=eval_seconds,
            eval_device=str(eval_args.device),
            eval_precision="fp16" if use_fp16 else "fp32",
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if eval_args.device.type == "cuda" else None,
        )
        logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
        logits = np.asarray(logits)
        is_regression = config["task"] == "stsb"
        predictions = logits.reshape(-1) if is_regression else np.argmax(logits, axis=-1)
        if len(predictions) != len(final):
            raise RuntimeError("Prediction count does not match sample IDs")
        value_type = float if is_regression else int
        records = [
            {"idx": int(idx), "label": value_type(label), "prediction": value_type(prediction)}
            for idx, label, prediction in zip(final["idx"], final["label"], predictions)
        ]
        (output / "predictions.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
