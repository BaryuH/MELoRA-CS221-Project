"""Final evaluation preserves the alignment of real model outputs and sample IDs."""
import json
import sys

from datasets import Dataset
from transformers import RobertaConfig, RobertaForSequenceClassification, default_data_collator

from src import project_evaluate


def test_evaluation_writes_predictions_with_correct_ids(monkeypatch, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "best_adapter").mkdir()
    (run / "selection.json").write_text("{}", encoding="utf-8")
    config = {"task": "sst2", "seed": 42, "split_seed": 2026, "max_length": 8,
              "model_revision": "a" * 40, "dataset_revision": "b" * 40,
              "data": {"manifest_sha256": "expected"}}
    (run / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    rows = Dataset.from_list([
        {"idx": 123, "input_ids": [0, 5, 2], "attention_mask": [1, 1, 1], "label": 0},
        {"idx": 456, "input_ids": [0, 6, 2], "attention_mask": [1, 1, 1], "label": 1},
    ])
    model = RobertaForSequenceClassification(RobertaConfig(vocab_size=30, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=16, num_labels=2))
    monkeypatch.setattr(project_evaluate.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(project_evaluate.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(project_evaluate.PeftModel, "from_pretrained", lambda base, path: base)
    monkeypatch.setattr(project_evaluate, "prepare_data", lambda *a, **kw: (None, None, rows, {"manifest_sha256": "expected"}))
    monkeypatch.setattr(project_evaluate, "DataCollatorWithPadding", lambda tokenizer: default_data_collator)
    monkeypatch.setattr(sys, "argv", ["project_evaluate", "--run-dir", str(run)])
    project_evaluate.main()
    records = [json.loads(line) for line in (run / "final_eval" / "predictions.jsonl").read_text().splitlines()]
    assert [(row["idx"], row["label"]) for row in records] == [(123, 0), (456, 1)]
    assert json.loads((run / "final_eval" / "metrics.json").read_text())["accuracy"] == sum(
        row["label"] == row["prediction"] for row in records) / 2
