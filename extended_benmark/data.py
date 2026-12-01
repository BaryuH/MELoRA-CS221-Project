"""Pinned Vietnamese sentiment datasets, leakage-safe splits, cache support, and metrics."""

import hashlib
from importlib.metadata import version
import json
import os
import random
from pathlib import Path
from typing import Optional, Sequence
import unicodedata

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset as _hf_load_dataset, load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.project_data import finite_predictions

load_dataset = _hf_load_dataset

DATASETS = {
    "vsfc": {
        "id": "uitnlp/vietnamese_students_feedback",
        "revision": "7b56c6cb1c9c8523249f407044c838660df3811a",
        "num_labels": 3,
    },
    "review": {
        "id": "anotherpolarbear/vietnamese-sentiment-analysis",
        "revision": "1f1c414a7f9777996dcf69c1487b9593bda80416",
        "num_labels": 5,
    },
}

# Cryptographic SHA-256 pins of normalized split records to guard external Google Drive / CSV bytes.
EXPECTED_RAW_SPLIT_HASHES = {
    "vsfc": {
        "train": "bfc022deab845b843c6a085fbd5fc1d5d7daf959dc3db7f72159244ae0669ed0",
        "validation": "af2984a9a622dae61e9ee73733f20ca87c1cdd321b2cfb19e45d3a3422cbabf9",
        "test": "1198881afe685195f5e7af190d741fd8cef878e30807577e0068b48995d5be80",
    },
    "review": {
        "train": "5b4509e67764d2012c6dcaf7625961c4d88bc23bfd6e78f619f436e0357072d5",
        "test": "4cf146aad1d130eb299911cb7bca4acc36cc1c77f849b078a8d834b1ad55df32",
    },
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


def _load_vn_from_hf_arrow_cache(dataset: str, split_names: Sequence[str]) -> Optional[DatasetDict]:
    pattern = "vietnamese_students_feedback" if dataset == "vsfc" else "vietnamese-sentiment-analysis"
    roots = []
    if os.environ.get("HF_DATASETS_CACHE"):
        roots.append(Path(os.environ["HF_DATASETS_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "datasets")
    roots.append(Path.home() / ".cache" / "huggingface" / "datasets")
    for root in roots:
        if not root.is_dir():
            continue
        found = {}
        for split in split_names:
            matches = sorted(root.glob(f"**/*{pattern}-{split}.arrow"))
            if matches:
                found[split] = Dataset.from_file(str(matches[0]))
        if len(found) == len(split_names):
            return DatasetDict(**found)
    return None


def _load_vn_raw(dataset: str, spec: dict, split_names: Sequence[str], cache_dir: Optional[str] = None) -> DatasetDict:
    use_disk_cache = (load_dataset is _hf_load_dataset) and bool(cache_dir or os.environ.get("MELORA_DATA_CACHE"))
    disk_path = None
    if use_disk_cache:
        base = Path(cache_dir or os.environ["MELORA_DATA_CACHE"])
        disk_path = base / f"vn--{dataset}--{spec['revision']}"
        if (disk_path / "dataset_dict.json").is_file():
            return load_from_disk(str(disk_path))
    try:
        raw = load_dataset(spec["id"], revision=spec["revision"])
    except (ConnectionError, OSError):
        if load_dataset is not _hf_load_dataset:
            raise
        cached = _load_vn_from_hf_arrow_cache(dataset, split_names)
        if cached is None:
            raise
        raw = cached
    if disk_path is not None and not (disk_path / "dataset_dict.json").is_file():
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = disk_path.with_name(f".{disk_path.name}.tmp-{os.getpid()}")
        DatasetDict(**{sp: raw[sp] for sp in split_names}).save_to_disk(str(tmp_path))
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
    dataset: str,
    model_id: str,
    tokenizer,
    output_dir,
    split_seed: int = 2026,
    max_length: int = 256,
    *,
    max_train_samples: Optional[int] = None,
    tokenize_splits: Sequence[str] = ("train", "dev", "test"),
    cache_dir: Optional[str] = None,
):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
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
    text_key, label_key = ("sentence", "sentiment") if dataset == "vsfc" else ("comment", "label")
    split_names = ["train", "validation", "test"] if dataset == "vsfc" else ["train", "test"]
    raw = _load_vn_raw(dataset, spec, split_names, cache_dir=cache_dir)

    records = {}
    for split in split_names:
        records[split] = []
        for i, row in enumerate(raw[split]):
            text = row[text_key]
            normalized = _normalize(text)
            raw_label = _label(row[label_key], dataset)
            records[split].append(
                {
                    "sample_id": f"{split}:{i}",
                    "group_hash": _hash(normalized),
                    "text_hash": _hash(text),
                    "raw_label": raw_label,
                    "label": raw_label if dataset == "vsfc" else raw_label - 1,
                }
            )

    raw_split_hashes = {name: _canonical_hash(rows) for name, rows in records.items()}
    if load_dataset is _hf_load_dataset:
        expected_hashes = EXPECTED_RAW_SPLIT_HASHES[dataset]
        if raw_split_hashes != expected_hashes:
            raise RuntimeError(
                f"Upstream raw split SHA-256 mismatch for {dataset}: expected {expected_hashes}, got {raw_split_hashes}"
            )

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
        indices = {
            "train": ("train", [eligible[i] for i in fit]),
            "dev": ("train", [eligible[i] for i in dev]),
            "test": ("test", list(range(len(raw["test"])))),
        }
    else:
        val_groups = {row["group_hash"] for row in records["validation"]}
        test_groups = {row["group_hash"] for row in records["test"]}
        train_groups = {row["group_hash"] for row in records["train"]}
        if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
            raise ValueError("Unexpected cross-split normalized text overlap detected in UIT-VSFC")
        indices = {
            name: (source, list(range(len(raw[source]))))
            for name, source in (("train", "train"), ("dev", "validation"), ("test", "test"))
        }

    subset_info = None
    if max_train_samples is not None:
        if max_train_samples <= 0:
            raise ValueError("max_train_samples must be positive")
        train_source, train_positions = indices["train"]
        if max_train_samples < len(train_positions):
            chosen = sorted(random.Random(split_seed).sample(range(len(train_positions)), max_train_samples))
            train_positions = [train_positions[i] for i in chosen]
            indices["train"] = (train_source, train_positions)
        subset_info = {"max_train_samples": max_train_samples, "selected_count": len(train_positions)}

    manifest_splits = {name: [records[source][i] for i in positions] for name, (source, positions) in indices.items()}
    overlap_removal = {
        "count": len(removed),
        "group_hashes": sorted({r["group_hash"] for r in removed}),
        "sample_ids": [r["sample_id"] for r in removed],
        "policy": (
            "Review train inputs matching normalized test inputs removed before splitting; test labels were not used for selection and test is unchanged."
            if dataset == "review"
            else "Official splits unchanged (verified zero cross-split overlap)."
        ),
    }
    split_identity = {
        "dataset": dataset,
        "dataset_id": spec["id"],
        "dataset_revision": spec["revision"],
        "split_seed": split_seed,
        "splits": manifest_splits,
        "raw_split_hashes": raw_split_hashes,
        "overlap_removal": overlap_removal,
    }
    if subset_info is not None:
        split_identity["train_subset"] = subset_info
    split_hash = _canonical_hash(split_identity)

    metadata = {
        "dataset": dataset,
        "dataset_id": spec["id"],
        "dataset_revision": spec["revision"],
        "num_labels": spec["num_labels"],
        "model_id": model_id,
        "preprocessor": preprocessor,
        "max_length": max_length,
        "split_seed": split_seed,
        "label_map": {str(i): i if dataset == "vsfc" else i - 1 for i in (range(3) if dataset == "vsfc" else range(1, 6))},
        "counts": {name: len(rows) for name, rows in manifest_splits.items()},
        "splits": manifest_splits,
        "raw_split_hashes": raw_split_hashes,
        "overlap_removal": overlap_removal,
        "split_hash": split_hash,
    }
    if subset_info is not None:
        metadata["train_subset"] = subset_info
    metadata["manifest_hash"] = _canonical_hash(metadata)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "data_manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    def tokenize(batch):
        texts = batch[text_key]
        if segment is not None:
            texts = [segment(text) for text in texts]
        return tokenizer(texts, truncation=True, max_length=max_length)

    use_tok_cache = (
        (load_dataset is _hf_load_dataset)
        and bool(cache_dir or os.environ.get("MELORA_DATA_CACHE"))
        and hasattr(tokenizer, "name_or_path")
    )
    tok_cache_root = Path(cache_dir or os.environ["MELORA_DATA_CACHE"]) / "tokenized" if use_tok_cache else None

    prepared = []
    length_stats = {}
    for name, (source, positions) in indices.items():
        selected = raw[source].select(positions)
        selected = selected.add_column("sample_id", [r["sample_id"] for r in manifest_splits[name]])
        if "label" in selected.column_names:
            selected = selected.remove_columns("label")
        selected = selected.add_column("label", [r["label"] for r in manifest_splits[name]])
        if name in tokenize_splits:
            tok_dir = None
            if tok_cache_root is not None:
                tok_key = _hash(f"{metadata['manifest_hash']}::{model_id}::{max_length}::{name}")
                tok_dir = tok_cache_root / f"{dataset}-{name}-{tok_key[:16]}"
            if tok_dir is not None and (tok_dir / "dataset_info.json").is_file():
                selected = load_from_disk(str(tok_dir))
            else:
                selected = selected.map(
                    tokenize,
                    batched=True,
                    remove_columns=[c for c in selected.column_names if c not in ("label", "sample_id")],
                )
                if tok_dir is not None and not tok_dir.exists():
                    tok_dir.parent.mkdir(parents=True, exist_ok=True)
                    tmp_dir = tok_dir.with_name(f".{tok_dir.name}.tmp-{os.getpid()}")
                    selected.save_to_disk(str(tmp_dir))
                    if not tok_dir.exists():
                        tmp_dir.replace(tok_dir)
            length_stats[name] = _length_summary(selected, max_length)
        prepared.append(selected)
    metadata["length_stats"] = length_stats
    return (*prepared, metadata)


def compute_metrics(eval_prediction):
    predictions, labels = finite_predictions(eval_prediction)
    predicted = np.argmax(predictions, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
    }
