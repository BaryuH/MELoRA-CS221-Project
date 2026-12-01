#!/usr/bin/env python
"""Explicitly evaluate a selected Vietnamese run on the official test split."""
import argparse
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

from extended_benmark.data import DATASETS, compute_metrics, prepare_data
from extended_benmark.train import MODELS, positive_int
from src.project_artifacts import evaluation_output, verify_selection
from src.project_train import ROOT, verify_eval_peft_model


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
    parser.add_argument("--batch-size", type=positive_int, default=8)
    args = parser.parse_args()
    _check_eval_runtime()
    run = Path(args.run_dir).resolve()
    config, selection = verify_selection(run)
    if config["model_id"] != MODELS[config["model"]] or config["dataset_spec"] != DATASETS[config["dataset"]]:
        raise RuntimeError("Run model or dataset specification differs from the current protocol")
    with evaluation_output(run, "test_eval") as output:
        set_seed(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"])
        _, _, test, metadata = prepare_data(
            config["dataset"],
            config["model_id"],
            tokenizer,
            output,
            split_seed=config["split_seed"],
            max_length=config["max_length"],
            max_train_samples=config.get("max_train_samples"),
            tokenize_splits=("test",),
        )
        if metadata["manifest_hash"] != config["data"]["manifest_hash"]:
            raise RuntimeError("Dataset or split manifest differs from the selected run")
        base = AutoModelForSequenceClassification.from_pretrained(
            config["model_id"],
            revision=config["model_revision"],
            num_labels=DATASETS[config["dataset"]]["num_labels"],
        )
        model = PeftModel.from_pretrained(base, run / "best_adapter")
        verify_eval_peft_model(model, run / "best_adapter")
        model.eval()
        use_fp16 = (config.get("precision") == "fp16") and torch.cuda.is_available()
        eval_kwargs = dict(
            output_dir=str(output / "trainer"),
            per_device_eval_batch_size=args.batch_size,
            report_to=[],
        )
        if use_fp16:
            eval_kwargs["fp16"] = True
        eval_args = TrainingArguments(**eval_kwargs)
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
        result = trainer.predict(test)
        if eval_args.device.type == "cuda":
            torch.cuda.synchronize()
        eval_seconds = time.perf_counter() - started
        metrics = compute_metrics(result)
        metrics.update(
            selection_sha256=selection["selection_sha256"],
            evaluation_split="test",
            evaluation_seconds=eval_seconds,
            eval_device=str(eval_args.device),
            eval_precision="fp16" if use_fp16 else "fp32",
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if eval_args.device.type == "cuda" else None,
        )
        logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
        predictions = np.argmax(np.asarray(logits), axis=-1)
        ids, labels = test["sample_id"], test["label"]
        if len(predictions) != len(ids) or len(labels) != len(ids):
            raise RuntimeError("Prediction count does not match test IDs and labels")
        records = (
            {"sample_id": sample_id, "label": int(label), "prediction": int(prediction)}
            for sample_id, label, prediction in zip(ids, labels, predictions)
        )
        with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
