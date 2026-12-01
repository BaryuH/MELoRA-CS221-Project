#!/usr/bin/env python
"""Explicitly evaluate a selected Vietnamese run on the official test split."""
import argparse
import json
from pathlib import Path

import numpy as np
from extended_benmark.train import MODELS, positive_int
from extended_benmark.data import DATASETS, compute_metrics, prepare_data
from src.project_artifacts import verify_selection, evaluation_output
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    config,selection=verify_selection(run)
    if config["model_id"] != MODELS[config["model"]] or config["dataset_spec"] != DATASETS[config["dataset"]]:
        raise RuntimeError("Run model or dataset specification differs from the current protocol")
    with evaluation_output(run,'test_eval') as output:
        set_seed(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"])
        _, _, test, metadata = prepare_data(
            config["dataset"], config["model_id"], tokenizer, output,
            split_seed=config["split_seed"], max_length=config["max_length"]
        )
        if metadata["manifest_hash"] != config["data"]["manifest_hash"]:
            raise RuntimeError("Dataset or split manifest differs from the selected run")
        base = AutoModelForSequenceClassification.from_pretrained(
            config["model_id"], revision=config["model_revision"],
            num_labels=DATASETS[config["dataset"]]["num_labels"]
        )
        model = PeftModel.from_pretrained(base, run / "best_adapter")
        model.eval()
        trainer = Trainer(
            model=model,
            args=TrainingArguments(output_dir=str(output / "trainer"), per_device_eval_batch_size=args.batch_size,
                                   report_to=[]),
            tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        )
        result = trainer.predict(test)
        metrics = compute_metrics(result)
        metrics.update(selection_sha256=selection['selection_sha256'],evaluation_split='test')
        logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
        predictions = np.argmax(np.asarray(logits), axis=-1)
        ids, labels = test["sample_id"], test["label"]
        if len(predictions) != len(ids) or len(labels) != len(ids):
            raise RuntimeError("Prediction count does not match test IDs and labels")
        records = ({"sample_id": sample_id, "label": int(label), "prediction": int(prediction)}
                   for sample_id, label, prediction in zip(ids, labels, predictions))
        with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2,allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
