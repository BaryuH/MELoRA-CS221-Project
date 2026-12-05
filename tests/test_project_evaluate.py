"""Final evaluation preserves the alignment of real model outputs and sample IDs."""
import json
import sys
import copy
import pytest

from datasets import Dataset
from transformers import RobertaConfig, RobertaForSequenceClassification, default_data_collator

from src import project_evaluate
from src.project_train import make_adapter_config
from src.project_artifacts import seal_selection
from peft import get_peft_model


@pytest.mark.parametrize('fail_first',[False,True])
def test_evaluation_writes_predictions_with_correct_ids(monkeypatch, tmp_path,fail_first):
    run = tmp_path / "run"
    run.mkdir()
    (run / "best_adapter").mkdir()
    config = {"task": "sst2", "seed": 42, "split_seed": 2026, "max_length": 8,
              'model':project_evaluate.MODEL,'method':'lora','primary_metric':'accuracy','global_step':1,
              "model_revision": "a" * 40, "dataset_revision": "b" * 40,
              "data": {"manifest_sha256": "expected"}}
    (run / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    rows = Dataset.from_list([
        {"idx": 123, "input_ids": [0, 5, 2], "attention_mask": [1, 1, 1], "label": 0},
        {"idx": 456, "input_ids": [0, 6, 2], "attention_mask": [1, 1, 1], "label": 1},
    ])
    model = RobertaForSequenceClassification(RobertaConfig(vocab_size=30, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=16, num_labels=2,_name_or_path=project_evaluate.MODEL))
    adapter=get_peft_model(copy.deepcopy(model),make_adapter_config('lora'))
    adapter.save_pretrained(run/'best_adapter')
    seal_selection(run,{'best_metric':.5,'metric':'accuracy','global_step':1})
    monkeypatch.setattr(project_evaluate.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(project_evaluate.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **kw: model)
    attempts=[]
    def prepare(*a,**k):
        attempts.append(1)
        if fail_first and len(attempts)==1: raise RuntimeError('Transient data failure')
        return None,None,rows,{'manifest_sha256':'expected'}
    monkeypatch.setattr(project_evaluate,'prepare_data',prepare)
    monkeypatch.setattr(project_evaluate, "DataCollatorWithPadding", lambda tokenizer: default_data_collator)
    monkeypatch.setattr(sys, "argv", ["project_evaluate", "--run-dir", str(run)])
    if fail_first:
        with pytest.raises(RuntimeError,match='Transient'): project_evaluate.main()
        assert not (run/'final_eval').exists()
    project_evaluate.main()
    records = [json.loads(line) for line in (run / "final_eval" / "predictions.jsonl").read_text().splitlines()]
    assert [(row["idx"], row["label"]) for row in records] == [(123, 0), (456, 1)]
    assert json.loads((run / "final_eval" / "metrics.json").read_text())["accuracy"] == sum(
        row["label"] == row["prediction"] for row in records) / 2
    before=(run/'final_eval/predictions.jsonl').read_bytes()
    with pytest.raises(FileExistsError): project_evaluate.main()
    assert (run/'final_eval/predictions.jsonl').read_bytes()==before


def test_split_check_ignores_cache_fingerprints_but_catches_sample_changes(tmp_path):
    import hashlib, json
    base={'task':'sst2','train':[{'idx':1}],'dev':[{'idx':2}],'final':[{'idx':3}]}
    def write(path,manifest):
        path.mkdir(); b=(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode(); (path/'sample_manifest.json').write_bytes(b); return b
    run=tmp_path/'run'; stored=write(run,{**base,'dataset_fingerprints':{'train':'a'}})
    cfg={'data':{'manifest_sha256':hashlib.sha256(stored).hexdigest()}}
    write(tmp_path/'same',{**base,'dataset_fingerprints':{'train':'DIFFERENT'}})
    project_evaluate._verify_split_matches(run,cfg,{'manifest_path':str(tmp_path/'same'/'sample_manifest.json'),'manifest_sha256':'x'})
    write(tmp_path/'bad',{**base,'dev':[{'idx':99}],'dataset_fingerprints':{'train':'a'}})
    with pytest.raises(RuntimeError,match='differs'):
        project_evaluate._verify_split_matches(run,cfg,{'manifest_path':str(tmp_path/'bad'/'sample_manifest.json'),'manifest_sha256':'x'})
    (run/'sample_manifest.json').write_text('{}')
    with pytest.raises(RuntimeError,match='modified'):
        project_evaluate._verify_split_matches(run,cfg,{'manifest_path':str(tmp_path/'same'/'sample_manifest.json'),'manifest_sha256':'x'})
