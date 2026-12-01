"""Check held-out evaluation loads the selected adapter and preserves sample IDs."""
import copy
import json
import sys

import numpy as np
import pytest
import torch
from datasets import Dataset
from peft import get_peft_model
from transformers import RobertaConfig, RobertaForSequenceClassification, TrainingArguments, default_data_collator

from extended_benmark import evaluate
from extended_benmark.data import DATASETS
from src.project_train import make_adapter_config
from src.project_artifacts import seal_selection


@pytest.mark.parametrize("method", ["lora", "melora"])
@pytest.mark.parametrize('fail_first',[False,True])
@pytest.mark.parametrize('model',['xlm-roberta-base','phobert-base-v2'])
def test_evaluate_selected_adapter_and_predictions(monkeypatch, tmp_path, method,fail_first,model):
    torch.manual_seed(42)
    backbone = RobertaForSequenceClassification(RobertaConfig(
        vocab_size=101, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=32, num_labels=3,
        _name_or_path=evaluate.MODELS[model],
    ))
    adapter = get_peft_model(copy.deepcopy(backbone), make_adapter_config(method))
    with torch.no_grad():
        for name, parameter in adapter.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.1)
    adapter.eval()
    rows = Dataset.from_dict({"input_ids": [[0, 5, 6, 2], [0, 8, 9, 2]],
                              "attention_mask": [[1, 1, 1, 1], [1, 1, 1, 1]],
                              "label": [0, 2], "sample_id": ["test:0", "test:1"]})
    with torch.no_grad():
        expected = adapter(input_ids=torch.tensor(rows["input_ids"]),
                           attention_mask=torch.tensor(rows["attention_mask"])).logits.argmax(-1).tolist()
    adapter.save_pretrained(tmp_path / "best_adapter")
    config = {"model": model, "model_id": evaluate.MODELS[model],
              'method':method,'primary_metric':'macro_f1','global_step':1,
              "dataset": "vsfc", "dataset_spec": DATASETS["vsfc"], "seed": 42,
              "model_revision": "test", "split_seed": 2026, "max_length": 128,
              "data": {"manifest_hash": "fixture"}}
    (tmp_path / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    seal_selection(tmp_path,{'best_metric':.5,'metric':'macro_f1','global_step':1})
    monkeypatch.setattr(evaluate.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(evaluate.AutoModelForSequenceClassification, "from_pretrained",
                        lambda *a, **k: copy.deepcopy(backbone))
    attempts=[]
    def prepare(*a,**k):
        attempts.append(1)
        if fail_first and len(attempts)==1: raise RuntimeError('Transient data failure')
        return None,None,rows,{'manifest_hash':'fixture'}
    monkeypatch.setattr(evaluate,'prepare_data',prepare)
    monkeypatch.setattr(evaluate, "DataCollatorWithPadding", lambda tokenizer: default_data_collator)
    monkeypatch.setattr(evaluate, "TrainingArguments", lambda **kw: TrainingArguments(no_cuda=True, **kw))
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run-dir", str(tmp_path)])
    if fail_first:
        with pytest.raises(RuntimeError,match='Transient'): evaluate.main()
        assert not (tmp_path/'test_eval').exists()
    evaluate.main()
    output = tmp_path / "test_eval"
    records = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [record["sample_id"] for record in records] == rows["sample_id"]
    assert [record["label"] for record in records] == rows["label"]
    assert [record["prediction"] for record in records] == expected
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["accuracy"] == pytest.approx(np.mean(np.array(expected) == rows["label"]))
    before=(output/'predictions.jsonl').read_bytes()
    with pytest.raises(FileExistsError): evaluate.main()
    assert (output/'predictions.jsonl').read_bytes()==before
