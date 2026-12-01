#!/usr/bin/env python
"""Evaluate a selected adapter once on GLUE official validation, never for tuning."""
import argparse
import json
from pathlib import Path

import numpy as np
from src.project_train import MODEL
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from src.project_data import compute_metrics, prepare_data
from src.project_artifacts import verify_selection, evaluation_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    run = Path(args.run_dir).resolve()
    config,selection=verify_selection(run)
    with evaluation_output(run,'final_eval') as output:
        set_seed(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=config["model_revision"])
        _, _, final, metadata = prepare_data(config["task"], tokenizer, config["split_seed"], output,
                                             config["max_length"], config["dataset_revision"])
        if metadata["manifest_sha256"] != config["data"]["manifest_sha256"]:
            raise RuntimeError("Dataset or train/dev split differs from the selected run")
        base = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=config["model_revision"], num_labels=1 if config["task"] == "stsb" else 2,
            finetuning_task=config["task"])
        model = PeftModel.from_pretrained(base, run / "best_adapter")
        model.eval()
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(output / "trainer"),
                per_device_eval_batch_size=args.batch_size,
                report_to=[],
            ),
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        result = trainer.predict(final)
        metrics = compute_metrics(config["task"], result)
        metrics.update(selection_sha256=selection['selection_sha256'],evaluation_split='official_validation')
        logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
        logits = np.asarray(logits)
        is_regression = config["task"] == "stsb"
        predictions = logits.reshape(-1) if is_regression else np.argmax(logits, axis=-1)
        if len(predictions) != len(final):
            raise RuntimeError("Prediction count does not match sample IDs")
        value_type = float if is_regression else int
        records = [{"idx": int(idx), "label": value_type(label), "prediction": value_type(prediction)}
                   for idx, label, prediction in zip(final["idx"], final["label"], predictions)]
        (output / "predictions.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2,allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
