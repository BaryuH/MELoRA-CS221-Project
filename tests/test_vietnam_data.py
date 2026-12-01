"""Offline coverage of Vietnamese data preparation and evaluation."""

from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset, DatasetDict

from extended_benmark import data


class Tokenizer:
    def __init__(self):
        self.seen = []

    def __call__(self, texts, truncation, max_length):
        self.seen.extend(texts)
        return {"input_ids": [[len(text)] for text in texts], "attention_mask": [[1] for _ in texts]}


def review():
    rows = [{"comment": f"comment {label} {i}", "label": label} for label in range(1, 6) for i in range(12)]
    rows.extend([{"comment": "duplicate text", "label": 1}, {"comment": "duplicate  text", "label": 2},
                 {"comment": "test overlap", "label": 3}])
    return DatasetDict(train=Dataset.from_list(rows), test=Dataset.from_list([
        {"comment": "test   overlap", "label": 5}, {"comment": "held out", "label": 1}]))


def vsfc():
    return DatasetDict(**{split: Dataset.from_list([
        {"sentence": f"{split} {i}", "sentiment": i % 3, "topic": 3} for i in range(6)])
        for split in ("train", "validation", "test")})


def test_review_grouped_split_and_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "load_dataset", lambda *args, **kwargs: review())
    first = data.prepare_data("review", "FacebookAI/xlm-roberta-base", Tokenizer(), tmp_path / "one")
    second = data.prepare_data("review", "FacebookAI/xlm-roberta-base", Tokenizer(), tmp_path / "two")
    train, dev, test, meta = first
    assert meta["manifest_hash"] == second[3]["manifest_hash"]
    assert meta["overlap_removal"]["count"] == 1
    assert len(test) == 2 and test["sample_id"] == ["test:0", "test:1"]
    assert set(r["group_hash"] for r in meta["splits"]["train"]).isdisjoint(
        r["group_hash"] for r in meta["splits"]["dev"])
    assert set(r["group_hash"] for split in ("train", "dev") for r in meta["splits"][split]).isdisjoint(
        r["group_hash"] for r in meta["splits"]["test"])
    assert set(train["label"] + dev["label"]) == set(range(5))
    assert all(r["label"] == r["raw_label"] - 1 for split in meta["splits"].values() for r in split)
    assert (tmp_path / "one" / "data_manifest.json").exists()


@pytest.mark.parametrize("dataset,bad", [("review", 0), ("review", 6), ("review", 1.5), ("vsfc", -1), ("vsfc", 3)])
def test_invalid_labels_rejected(monkeypatch, tmp_path, dataset, bad):
    raw = review() if dataset == "review" else vsfc()
    field = "label" if dataset == "review" else "sentiment"
    rows = raw["train"].to_list()
    rows[0][field] = bad
    raw["train"] = Dataset.from_list(rows)
    monkeypatch.setattr(data, "load_dataset", lambda *args, **kwargs: raw)
    with pytest.raises(ValueError, match="label"):
        data.prepare_data(dataset, "FacebookAI/xlm-roberta-base", Tokenizer(), tmp_path)


def test_vsfc_official_splits_and_raw_xlmr(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "load_dataset", lambda dataset_id, *, revision: vsfc())
    tokenizer = Tokenizer()
    train, dev, test, meta = data.prepare_data("vsfc", "FacebookAI/xlm-roberta-base", tokenizer, tmp_path)
    assert [len(train), len(dev), len(test)] == [6, 6, 6]
    assert dev["sample_id"][0] == "validation:0"
    assert tokenizer.seen[0] == "train 0"
    assert meta["preprocessor"]["name"] == "raw_text"
    assert train["label"] == [0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("model", ["vinai/phobert-base", "vinai/phobert-base-v2"])
def test_phobert_segments_every_input(monkeypatch, tmp_path, model):
    import sys
    fake = SimpleNamespace(ViTokenizer=SimpleNamespace(tokenize=lambda text: "SEG:" + text))
    monkeypatch.setitem(sys.modules, "pyvi", fake)
    monkeypatch.setattr(data, "version", lambda name: "0.1.1")
    monkeypatch.setattr(data, "load_dataset", lambda *args, **kwargs: vsfc())
    tokenizer = Tokenizer()
    *_, meta = data.prepare_data("vsfc", model, tokenizer, tmp_path)
    assert len(tokenizer.seen) == 18 and all(text.startswith("SEG:") for text in tokenizer.seen)
    assert meta["preprocessor"]["version"] == "0.1.1"


def test_metrics():
    prediction = SimpleNamespace(predictions=np.array([[3, 0], [0, 3], [0, 3]]), label_ids=np.array([0, 1, 0]))
    metrics = data.compute_metrics(prediction)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),float('-inf')])
def test_invalid_logits_cannot_become_perfect_predictions(bad):
    with pytest.raises(ValueError,match='finite'):
        data.compute_metrics(SimpleNamespace(predictions=np.array([[0,bad],[2,0]]),label_ids=np.array([1,0])))
