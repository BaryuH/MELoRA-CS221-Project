"""Leakage-aware GLUE data preparation, local cache fallback, and task-specific metrics."""

import hashlib
import json
import math
import os
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset as _hf_load_dataset, load_from_disk
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

load_dataset = _hf_load_dataset

TASK_KEYS = {
    "sst2": ("sentence",),
    "cola": ("sentence",),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
}


def _group_key(row, keys):
    parts = tuple(" ".join(unicodedata.normalize("NFC", row[key]).split()) for key in keys)
    return tuple(sorted(parts)) if len(parts) == 2 else parts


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
    target = math.ceil(len(dataset) * 0.10)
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


def _load_glue_from_hf_arrow_cache(task: str) -> Optional[DatasetDict]:
    """Fallback to local Hugging Face Arrow cache when Hub metadata returns HTTP 429 or is offline."""
    roots = []
    if os.environ.get("HF_DATASETS_CACHE"):
        roots.append(Path(os.environ["HF_DATASETS_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "datasets")
    roots.append(Path.home() / ".cache" / "huggingface" / "datasets")
    expected_train_sizes = {"sst2": 67349, "mrpc": 3668, "stsb": 5749, "cola": 8551}
    for root in roots:
        glue_root = root / "glue"
        if not glue_root.is_dir():
            continue
        for train_arrow in sorted(glue_root.glob("**/glue-train.arrow")):
            val_arrow = train_arrow.with_name("glue-validation.arrow")
            if not val_arrow.is_file():
                continue
            path_parts = {part.lower() for part in train_arrow.parts}
            matched_name = any(part == task or part.startswith(f"{task}-") for part in path_parts)
            train_ds = Dataset.from_file(str(train_arrow))
            if matched_name or len(train_ds) == expected_train_sizes.get(task):
                val_ds = Dataset.from_file(str(val_arrow))
                return DatasetDict(train=train_ds, validation=val_ds)
    return None


def _load_glue_raw(task: str, dataset_revision: Optional[str], cache_dir: Optional[str] = None) -> DatasetDict:
    use_disk_cache = (load_dataset is _hf_load_dataset) and bool(cache_dir or os.environ.get("MELORA_DATA_CACHE"))
    disk_path = None
    if use_disk_cache:
        base = Path(cache_dir or os.environ["MELORA_DATA_CACHE"])
        rev_tag = dataset_revision or "default"
        disk_path = base / f"glue--{task}--{rev_tag}"
        if (disk_path / "dataset_dict.json").is_file():
            return load_from_disk(str(disk_path))
    try:
        raw = load_dataset("glue", task, revision=dataset_revision)
    except (ConnectionError, OSError):
        if load_dataset is not _hf_load_dataset:
            raise
        cached = _load_glue_from_hf_arrow_cache(task)
        if cached is None:
            raise
        raw = cached
    if disk_path is not None and not (disk_path / "dataset_dict.json").is_file():
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = disk_path.with_name(f".{disk_path.name}.tmp-{os.getpid()}")
        DatasetDict(train=raw["train"], validation=raw["validation"]).save_to_disk(str(tmp_path))
        if not disk_path.exists():
            tmp_path.replace(disk_path)
    return raw


def _length_summary(dataset, max_length: int) -> dict:
    lengths = [len(ids) for ids in dataset["input_ids"]] if "input_ids" in dataset.column_names else []
    n = len(lengths)
    at_cap = sum(length >= max_length for length in lengths)
    return {
        "count": n,
        "max_observed_tokens": max(lengths) if lengths else 0,
        "at_max_length_count": at_cap,
        "at_max_length_rate": (at_cap / n) if n else 0.0,
    }


def prepare_data(
    task: str,
    tokenizer,
    split_seed: int,
    output_dir,
    max_length: int,
    dataset_revision: Optional[str] = None,
    *,
    max_train_samples: Optional[int] = None,
    tokenize_splits: Sequence[str] = ("train", "dev", "final"),
    cache_dir: Optional[str] = None,
) -> Tuple:
    """Split official train by normalized text; reserve validation for final evaluation.

    The returned datasets retain original ``idx`` and ``label`` columns. The manifest
    records IDs, labels and group hashes without storing the source text.
    """
    if task not in TASK_KEYS:
        raise ValueError(f"Unsupported GLUE task: {task}")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    keys = TASK_KEYS[task]
    raw = _load_glue_raw(task, dataset_revision, cache_dir=cache_dir)
    train_source, final_source = raw["train"], raw["validation"]
    _validate_rows(train_source, task, "train")
    _validate_rows(final_source, task, "validation")
    final_keys = {_group_key(row, keys) for row in final_source}
    eligible = [i for i, row in enumerate(train_source) if _group_key(row, keys) not in final_keys]
    removed = [row["idx"] for row in train_source if _group_key(row, keys) in final_keys]
    clean = train_source.select(eligible)
    train_indices, dev_indices = _split_groups(clean, keys, split_seed)
    train = clean.select(train_indices)
    dev = clean.select(dev_indices)

    subset_info = None
    if max_train_samples is not None:
        if max_train_samples <= 0:
            raise ValueError("max_train_samples must be positive")
        if max_train_samples < len(train):
            chosen = sorted(random.Random(split_seed).sample(range(len(train)), max_train_samples))
            train = train.select(chosen)
        subset_info = {"max_train_samples": max_train_samples, "selected_count": len(train)}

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
        "final": entries(final_source),
        "dev_fraction": 0.10,
        "overlap_removal": {
            "count": len(removed),
            "sample_ids": removed,
            "policy": "Remove normalized train inputs matching official validation before fit/dev splitting; final unchanged.",
        },
    }
    if subset_info is not None:
        manifest["train_subset"] = subset_info

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path / "sample_manifest.json"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    def tokenize(batch):
        return tokenizer(*(batch[key] for key in keys), truncation=True, max_length=max_length)

    length_stats = {}
    if "train" in tokenize_splits:
        train = train.map(tokenize, batched=True)
        length_stats["train"] = _length_summary(train, max_length)
    if "dev" in tokenize_splits:
        dev = dev.map(tokenize, batched=True)
        length_stats["dev"] = _length_summary(dev, max_length)
    final = final_source
    if "final" in tokenize_splits:
        final = final_source.map(tokenize, batched=True)
        length_stats["final"] = _length_summary(final, max_length)

    metadata = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "dataset_revision": dataset_revision,
        "dataset_fingerprints": fingerprints,
        "counts": {"train": len(train), "dev": len(dev), "final": len(final)},
        "max_length": max_length,
        "length_stats": length_stats,
    }
    if subset_info is not None:
        metadata["train_subset"] = subset_info
    return train, dev, final, metadata


def finite_predictions(eval_prediction):
    predictions = eval_prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predictions = np.asarray(predictions)
    labels = np.asarray(eval_prediction.label_ids).reshape(-1)
    if predictions.ndim not in (1, 2) or len(labels) == 0 or len(predictions) != len(labels):
        raise ValueError("Expected nonempty aligned predictions and labels")
    if not np.isfinite(predictions).all() or not np.isfinite(labels).all():
        raise ValueError("Predictions and labels must be finite before computing metrics")
    return predictions, labels


def compute_metrics(task: str, eval_prediction) -> dict:
    """Return GLUE metrics, defining undefined correlations as zero."""
    if task not in TASK_KEYS:
        raise ValueError(f"Unsupported GLUE task: {task}")
    predictions, labels = finite_predictions(eval_prediction)
    if task == "stsb":
        predictions = predictions.reshape(-1)
        if len(labels) < 2 or np.ptp(labels) == 0 or np.ptp(predictions) == 0:
            return {"pearson": 0.0, "spearmanr": 0.0}
        pearson = float(pearsonr(predictions, labels)[0])
        spearman = float(spearmanr(predictions, labels)[0])
        return {
            "pearson": pearson if math.isfinite(pearson) else 0.0,
            "spearmanr": spearman if math.isfinite(spearman) else 0.0,
        }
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
