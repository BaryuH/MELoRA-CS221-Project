"""Leakage-aware GLUE data preparation and task-specific metrics."""

import hashlib
import json
import math
import random
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


TASK_KEYS = {
    "sst2": ("sentence",),
    "cola": ("sentence",),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
}


def _group_key(row, keys):
    return tuple(" ".join(unicodedata.normalize("NFC", row[key]).split()) for key in keys)


def _group_fingerprint(key):
    encoded = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_rows(dataset, task, split):
    ids = set()
    for row in dataset:
        idx, label = row["idx"], row["label"]
        if idx in ids:
            raise ValueError(f"Duplicate idx {idx!r} in {split}")
        ids.add(idx)
        if task == "stsb":
            valid = label is not None and math.isfinite(label) and 0 <= label <= 5
        else:
            valid = label in (0, 1)
        if not valid:
            raise ValueError(f"Invalid {task} label {label!r} in {split} at idx {idx}")


def _split_groups(dataset, keys, seed):
    groups = defaultdict(list)
    for index, row in enumerate(dataset):
        groups[_group_key(row, keys)].append(index)
    if len(groups) < 2:
        raise ValueError("At least two distinct text groups are required for a train/dev split")
    # Sort before shuffling so group choice is independent of dataset encounter order.
    group_keys = sorted(groups)
    random.Random(seed).shuffle(group_keys)
    target = math.ceil(len(dataset) * 0.05)
    selected = set()
    count = 0
    for key in group_keys[:-1]:
        selected.add(key)
        count += len(groups[key])
        if count >= target:
            break
    if count < target:
        selected = {group_keys[-1]}
    train_indices, dev_indices = [], []
    for key, indices in groups.items():
        (dev_indices if key in selected else train_indices).extend(indices)
    return sorted(train_indices), sorted(dev_indices)


def prepare_data(task, tokenizer, split_seed, output_dir, max_length, dataset_revision=None):
    """Split official train by normalized text; reserve validation for final evaluation.

    The returned datasets retain original ``idx`` and ``label`` columns. The manifest
    records IDs, labels and group hashes without storing the source text.
    """
    if task not in TASK_KEYS:
        raise ValueError(f"Unsupported GLUE task: {task}")
    keys = TASK_KEYS[task]
    raw = load_dataset("glue", task, revision=dataset_revision)
    train_source, final_source = raw["train"], raw["validation"]
    _validate_rows(train_source, task, "train")
    _validate_rows(final_source, task, "validation")
    train_indices, dev_indices = _split_groups(train_source, keys, split_seed)
    train = train_source.select(train_indices)
    dev = train_source.select(dev_indices)
    fingerprints = {"train": train_source._fingerprint, "validation": final_source._fingerprint}

    def entries(dataset):
        return [
            {"idx": row["idx"], "label": row["label"], "group_fingerprint": _group_fingerprint(_group_key(row, keys))}
            for row in dataset
        ]

    manifest = {
        "task": task,
        "split_seed": split_seed,
        "dataset_revision": dataset_revision,
        "dataset_fingerprints": fingerprints,
        "train": entries(train),
        "dev": entries(dev),
    }
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path / "sample_manifest.json"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    def tokenize(batch):
        return tokenizer(*(batch[key] for key in keys), truncation=True, max_length=max_length)

    train = train.map(tokenize, batched=True)
    dev = dev.map(tokenize, batched=True)
    final = final_source.map(tokenize, batched=True)
    metadata = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "dataset_revision": dataset_revision,
        "dataset_fingerprints": fingerprints,
        "counts": {"train": len(train), "dev": len(dev), "final": len(final)},
    }
    return train, dev, final, metadata


def compute_metrics(task, eval_prediction):
    """Return GLUE metrics, defining undefined correlations as zero."""
    if task not in TASK_KEYS:
        raise ValueError(f"Unsupported GLUE task: {task}")
    predictions = eval_prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predictions = np.asarray(predictions)
    labels = np.asarray(eval_prediction.label_ids).reshape(-1)
    if task == "stsb":
        predictions = predictions.reshape(-1)
        if len(labels) < 2 or np.ptp(labels) == 0 or np.ptp(predictions) == 0:
            return {"pearson": 0.0, "spearmanr": 0.0}
        pearson = float(pearsonr(predictions, labels)[0])
        spearman = float(spearmanr(predictions, labels)[0])
        return {"pearson": pearson if math.isfinite(pearson) else 0.0,
                "spearmanr": spearman if math.isfinite(spearman) else 0.0}
    predictions = np.argmax(predictions, axis=-1) if predictions.ndim > 1 else predictions.reshape(-1)
    if len(labels) == 0:
        if task == "cola":
            return {"matthews_correlation": 0.0}
        if task == "mrpc":
            return {"accuracy": 0.0, "f1": 0.0}
        return {"accuracy": 0.0}
    if task == "cola":
        return {"matthews_correlation": float(matthews_corrcoef(labels, predictions))}
    result = {"accuracy": float(accuracy_score(labels, predictions))}
    if task == "mrpc":
        result["f1"] = float(f1_score(labels, predictions, zero_division=0))
    return result
