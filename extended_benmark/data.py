"""Pinned Vietnamese sentiment datasets, leakage-safe splits and metrics."""

import hashlib
import json
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score


DATASETS = {
    "vsfc": {"id": "uitnlp/vietnamese_students_feedback", "revision": "7b56c6cb1c9c8523249f407044c838660df3811a", "num_labels": 3},
    "review": {"id": "anotherpolarbear/vietnamese-sentiment-analysis", "revision": "1f1c414a7f9777996dcf69c1487b9593bda80416", "num_labels": 5},
}


def _normalize(text):
    if not isinstance(text, str):
        raise ValueError("Input text must be a string")
    return " ".join(unicodedata.normalize("NFC", text).split())


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_hash(value):
    return _hash(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _label(value, dataset):
    # Reject booleans, fractional values, missing values and arbitrary strings.
    if isinstance(value, bool):
        raise ValueError(f"Invalid {dataset} label: {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Invalid {dataset} label: {value!r}") from None
    if str(value).strip() != str(number):
        raise ValueError(f"Invalid {dataset} label: {value!r}")
    low, high = (0, 2) if dataset == "vsfc" else (1, 5)
    if not low <= number <= high:
        raise ValueError(f"Invalid {dataset} label: {value!r}")
    return number


def _grouped_stratified_split(rows, seed):
    """Reserve one stratified fold without splitting identical text groups."""
    groups = [row["group_hash"] for row in rows]
    if len(set(groups)) < 10:
        raise ValueError("At least ten distinct training input groups are required")
    labels = [row["label"] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fit, dev = next(splitter.split(np.zeros(len(rows)), labels, groups))
    return fit.tolist(), dev.tolist()


def prepare_data(dataset, model_id, tokenizer, output_dir, split_seed=2026, max_length=128):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    if model_id in ("vinai/phobert-base", "vinai/phobert-base-v2"):
        from pyvi import ViTokenizer
        segment = ViTokenizer.tokenize
        preprocessor = {"name": "pyvi.ViTokenizer.tokenize", "version": version("pyvi")}
        if preprocessor["version"] != "0.1.1":
            raise RuntimeError("PhoBERT requires pyvi==0.1.1")
    elif model_id == "FacebookAI/xlm-roberta-base":
        segment = None
        preprocessor = {"name": "raw_text", "version": None}
    else:
        raise ValueError(f"Unsupported model: {model_id}")

    spec = DATASETS[dataset]
    kwargs = {"revision": spec["revision"]}
    if dataset == "vsfc":
        kwargs["trust_remote_code"] = True
    raw = load_dataset(spec["id"], **kwargs)
    text_key, label_key = ("sentence", "sentiment") if dataset == "vsfc" else ("comment", "label")
    split_names = ["train", "validation", "test"] if dataset == "vsfc" else ["train", "test"]
    records = {}
    for split in split_names:
        records[split] = []
        for i, row in enumerate(raw[split]):
            text = row[text_key]
            normalized = _normalize(text)
            raw_label = _label(row[label_key], dataset)
            records[split].append({"sample_id": f"{split}:{i}", "group_hash": _hash(normalized),
                                   "text_hash": _hash(text), "raw_label": raw_label,
                                   "label": raw_label if dataset == "vsfc" else raw_label - 1})

    removed = []
    if dataset == "review":
        test_groups = {row["group_hash"] for row in records["test"]}
        eligible = []
        for i, row in enumerate(records["train"]):
            if row["group_hash"] in test_groups:
                removed.append(row)
            else:
                eligible.append(i)
        eligible_rows = [records["train"][i] for i in eligible]
        fit, dev = _grouped_stratified_split(eligible_rows, split_seed)
        indices = {"train": ("train", [eligible[i] for i in fit]),
                   "dev": ("train", [eligible[i] for i in dev]),
                   "test": ("test", list(range(len(raw["test"]))))}
    else:
        indices = {name: (source, list(range(len(raw[source])))) for name, source in
                   (("train", "train"), ("dev", "validation"), ("test", "test"))}

    manifest_splits = {name: [records[source][i] for i in positions]
                       for name, (source, positions) in indices.items()}
    metadata = {
        "dataset": dataset, "dataset_id": spec["id"], "dataset_revision": spec["revision"],
        "num_labels": spec["num_labels"], "model_id": model_id, "preprocessor": preprocessor,
        "max_length": max_length, "split_seed": split_seed,
        "label_map": {str(i): i if dataset == "vsfc" else i - 1 for i in
                      (range(3) if dataset == "vsfc" else range(1, 6))},
        "counts": {name: len(rows) for name, rows in manifest_splits.items()},
        "splits": manifest_splits,
        "raw_split_hashes": {name: _canonical_hash(rows) for name, rows in records.items()},
        "overlap_removal": {"count": len(removed), "group_hashes": sorted({r["group_hash"] for r in removed}),
                            "sample_ids": [r["sample_id"] for r in removed],
                            "policy": "Review train inputs matching normalized test inputs removed before splitting; test labels were not used for selection and test is unchanged." if dataset == "review" else "Official splits unchanged."},
    }
    metadata["manifest_hash"] = _canonical_hash(metadata)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "data_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def tokenize(batch):
        texts = batch[text_key]
        if segment is not None:
            texts = [segment(text) for text in texts]
        return tokenizer(texts, truncation=True, max_length=max_length)

    prepared = []
    for name, (source, positions) in indices.items():
        selected = raw[source].select(positions)
        selected = selected.add_column("sample_id", [r["sample_id"] for r in manifest_splits[name]])
        # VSFC already has no classifier label; review's original label is replaced.
        if "label" in selected.column_names:
            selected = selected.remove_columns("label")
        selected = selected.add_column("label", [r["label"] for r in manifest_splits[name]])
        selected = selected.map(tokenize, batched=True, remove_columns=[c for c in selected.column_names if c not in ("label", "sample_id")])
        prepared.append(selected)
    return (*prepared, metadata)


def compute_metrics(eval_prediction):
    predictions = eval_prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predicted = np.argmax(predictions, axis=-1)
    return {"accuracy": float(accuracy_score(eval_prediction.label_ids, predicted)),
            "macro_f1": float(f1_score(eval_prediction.label_ids, predicted, average="macro", zero_division=0))}
