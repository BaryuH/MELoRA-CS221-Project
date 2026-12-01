"""Offline tests for grouped GLUE splits and task metrics."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset, DatasetDict

from src import project_data


class Tokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, *texts, truncation, max_length):
        self.calls.append((texts, truncation, max_length))
        return {"input_ids": [[len(text)] for text in texts[0]], "attention_mask": [[1] for _ in texts[0]]}


def make_data(task):
    keys = project_data.TASK_KEYS[task]
    rows = []
    for index in range(40):
        row = {"idx": index, "label": float(index % 6) if task == "stsb" else index % 2}
        row[keys[0]] = f"sentence {index}"
        if len(keys) == 2:
            row[keys[1]] = f"pair {index}"
        rows.append(row)
    # Different Unicode representations and whitespace must remain in one group,
    # even when the two labels differ.
    rows[0][keys[0]] = "  cafe\u0301  example "
    rows[1][keys[0]] = "caf\u00e9\texample"
    if len(keys) == 2:
        rows[0][keys[1]] = " shared  pair "
        rows[1][keys[1]] = "shared pair"
    final = [dict(rows[0], idx=100), dict(rows[2], idx=101)]
    return DatasetDict(train=Dataset.from_list(rows), validation=Dataset.from_list(final))


@pytest.mark.parametrize("task", ["sst2", "cola", "mrpc", "stsb"])
def test_grouped_split_and_manifest_are_deterministic(monkeypatch, tmp_path, task):
    raw = make_data(task)
    calls = []

    def load(name, config, revision):
        calls.append((name, config, revision))
        return raw

    monkeypatch.setattr(project_data, "load_dataset", load)
    tokenizer = Tokenizer()
    train, dev, final, meta = project_data.prepare_data(task, tokenizer, 2026, tmp_path / "a", 128, "revision")
    train2, dev2, _, meta2 = project_data.prepare_data(task, Tokenizer(), 2026, tmp_path / "b", 128, "revision")
    assert calls == [("glue", task, "revision")] * 2
    assert train["idx"] == train2["idx"] and dev["idx"] == dev2["idx"]
    assert len(dev) >= 4 and len(train) + len(dev) == 37
    assert set(train["idx"]).isdisjoint(dev["idx"])
    assert not ({0,1,2} & set(train['idx']+dev['idx']))
    assert final["idx"] == [100, 101]
    assert all(len(call[0]) == len(project_data.TASK_KEYS[task]) and call[1:] == (True, 128) for call in tokenizer.calls)
    manifest_bytes = (tmp_path / "a" / "sample_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert meta["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest() == meta2["manifest_sha256"]
    assert manifest["dataset_revision"] == "revision"
    assert manifest["dataset_fingerprints"] == {"train": raw["train"]._fingerprint, "validation": raw["validation"]._fingerprint}
    assert {entry["idx"] for entry in manifest["train"]} == set(train["idx"])
    assert {entry["idx"] for entry in manifest["dev"]} == set(dev["idx"])
    assert {entry["group_fingerprint"] for entry in manifest["train"]}.isdisjoint(
        entry["group_fingerprint"] for entry in manifest["dev"]
    )
    assert meta["counts"] == {"train": len(train), "dev": len(dev), "final": 2}


def test_unbalanced_groups_still_reserve_ten_percent():
    rows = [{"sentence": "large"}] * 99 + [{"sentence": "small"}]
    train, dev = project_data._split_groups(rows, ("sentence",), 2026)
    assert train and len(dev) >= 10
    assert {rows[i]["sentence"] for i in train}.isdisjoint(rows[i]["sentence"] for i in dev)


@pytest.mark.parametrize("task,bad_label", [("sst2", -1), ("mrpc", 2), ("cola", -1), ("stsb", float("nan")), ("stsb", 5.5)])
def test_invalid_labels_are_rejected(monkeypatch, tmp_path, task, bad_label):
    raw = make_data(task)
    invalid = raw["validation"].to_list()
    invalid[0]["label"] = bad_label
    raw["validation"] = Dataset.from_list(invalid)
    monkeypatch.setattr(project_data, "load_dataset", lambda *args, **kwargs: raw)
    with pytest.raises(ValueError, match="Invalid"):
        project_data.prepare_data(task, Tokenizer(), 2026, tmp_path, 128)


def prediction(values, labels):
    return SimpleNamespace(predictions=np.asarray(values), label_ids=np.asarray(labels))


def test_classification_metrics():
    data = prediction([[2, 0], [0, 2], [0, 2], [2, 0]], [0, 1, 0, 1])
    assert project_data.compute_metrics("sst2", data) == {"accuracy": 0.5}
    assert project_data.compute_metrics("mrpc", data) == {"accuracy": 0.5, "f1": 0.5}
    assert project_data.compute_metrics("cola", data) == {"matthews_correlation": 0.0}
    assert project_data.compute_metrics("mrpc", prediction([[1, 0]], [0]))["f1"] == 0.0


def test_regression_metrics_and_degenerate_cases():
    result = project_data.compute_metrics("stsb", prediction([[1], [2], [3]], [3, 2, 1]))
    assert result["pearson"] == pytest.approx(-1)
    assert result["spearmanr"] == pytest.approx(-1)
    assert project_data.compute_metrics("stsb", prediction([[1], [1]], [0, 1])) == {"pearson": 0.0, "spearmanr": 0.0}
    assert project_data.compute_metrics("stsb", prediction([[1]], [1])) == {"pearson": 0.0, "spearmanr": 0.0}


@pytest.mark.parametrize('task', ['sst2','mrpc','cola','stsb'])
def test_final_text_never_enters_fit_or_internal_dev(monkeypatch,tmp_path,task):
    raw=make_data(task)
    monkeypatch.setattr(project_data,'load_dataset',lambda *a,**k:raw)
    fit,dev,final,meta=project_data.prepare_data(task,Tokenizer(),2026,tmp_path,128,'revision')
    assert not ({0,1,2} & set(fit['idx']+dev['idx']))
    assert final['idx']==[100,101]
    body=json.loads((tmp_path/'sample_manifest.json').read_text(encoding='utf-8'))
    assert body['overlap_removal']['sample_ids']==[0,1,2]
    assert body['final'][0]['idx']==100
    assert meta['counts']['train']+meta['counts']['dev']==37


def test_internal_dev_reserves_ten_percent():
    rows=[{'sentence':f'unique {i}'} for i in range(100)]
    fit,dev=project_data._split_groups(rows,('sentence',),2026)
    assert (len(fit),len(dev))==(90,10)


@pytest.mark.parametrize('task',['sst2','mrpc','cola','stsb'])
@pytest.mark.parametrize('bad',[float('nan'),float('inf'),float('-inf')])
def test_invalid_logits_fail_before_checkpoint_selection(task,bad):
    values=[[0,bad],[2,0]] if task!='stsb' else [[bad],[1]]
    with pytest.raises(ValueError,match='finite'):
        project_data.compute_metrics(task,prediction(values,[1,0]))
