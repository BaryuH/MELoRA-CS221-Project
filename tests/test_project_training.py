"""Real CPU Trainer updates must produce reloadable, sealed selected adapters."""
import copy
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast,RobertaConfig,RobertaForSequenceClassification
from peft import PeftModel

from src import project_train
from src.project_artifacts import verify_selection


@pytest.mark.parametrize('task',['sst2','stsb'])
@pytest.mark.parametrize('method',['lora','melora'])
def test_tiny_training_saves_a_bound_reloadable_selection(monkeypatch,tmp_path,task,method):
    torch.manual_seed(42)
    base=RobertaForSequenceClassification(RobertaConfig(vocab_size=20,hidden_size=16,num_hidden_layers=1,
        num_attention_heads=2,intermediate_size=32,max_position_embeddings=32,
        num_labels=1 if task=='stsb' else 2,_name_or_path=project_train.MODEL))
    raw=Tokenizer(WordLevel({'<unk>':0,'<pad>':1,'one':2,'two':3,'three':4,'four':5},unk_token='<unk>'))
    raw.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='<unk>',pad_token='<pad>')
    rows=Dataset.from_dict({'input_ids':[[0,2,3,4,2],[0,4,5,3,2],[0,3,2,5,2],[0,5,4,2,2]]*2,
        'attention_mask':[[1]*5]*8,'label':[float(i%4) if task=='stsb' else i%2 for i in range(8)]})
    run=tmp_path/'run'
    args=SimpleNamespace(task=task,method=method,output_dir=str(run),model_revision='a'*40,
        dataset_revision='b'*40,max_steps=2,epochs=1.,batch_size=4,gradient_accumulation_steps=1,
        seed=42,split_seed=2026,max_length=16,learning_rate=4e-4,precision='fp32')
    monkeypatch.setattr(project_train,'parse_args',lambda:args)
    monkeypatch.setattr(project_train.AutoTokenizer,'from_pretrained',lambda *a,**k:tokenizer)
    monkeypatch.setattr(project_train.AutoModelForSequenceClassification,'from_pretrained',lambda *a,**k:copy.deepcopy(base))
    monkeypatch.setattr(project_train,'prepare_data',lambda *a,**k:(rows,rows,rows,{'manifest_sha256':'fixture'}))
    project_train.main()
    config,selection=verify_selection(run)
    assert selection['global_step']==2 and selection['metric']==project_train.PRIMARY_METRICS[task]
    assert config['parameter_counts']['adapter']==512
    assert config['runtime']['precision']=='fp32' and config['runtime']['training_seconds']>0
    restored=PeftModel.from_pretrained(copy.deepcopy(base),run/'best_adapter').eval()
    with torch.no_grad():
        assert restored(input_ids=torch.tensor(rows['input_ids'][:1])).logits.shape==(1,1 if task=='stsb' else 2)
