"""Selected weights and protocol must stay bound until held-out evaluation."""
import json
from pathlib import Path

import pytest


def selected_run(tmp_path):
    path=tmp_path/'best_adapter';path.mkdir()
    (path/'adapter_model.bin').write_bytes(b'adapter test fixture, not a trained model')
    (path/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','base_model_name_or_path':'FacebookAI/roberta-base'}))
    cfg={'model':'FacebookAI/roberta-base','method':'lora','primary_metric':'accuracy','global_step':10,
         'task':'sst2','seed':42,'model_revision':'a'*40,'data':{'manifest_sha256':'fixture'}}
    (tmp_path/'resolved_config.json').write_text(json.dumps(cfg))
    return cfg


@pytest.mark.parametrize('change',['weights','adapter_config','config','selection','new_file','missing_file'])
def test_changed_artifacts_are_rejected_before_evaluation(tmp_path,change):
    from src.project_artifacts import seal_selection,verify_selection
    selected_run(tmp_path)
    seal_selection(tmp_path,{'best_checkpoint':'checkpoints/checkpoint-10','best_metric':.8,'metric':'accuracy','global_step':10})
    verify_selection(tmp_path)
    if change=='weights': (tmp_path/'best_adapter/adapter_model.bin').write_bytes(b'other run')
    if change=='adapter_config': (tmp_path/'best_adapter/adapter_config.json').write_text('{}')
    if change=='config': (tmp_path/'resolved_config.json').write_text('{}')
    if change=='selection': (tmp_path/'selection.json').write_text('{}')
    if change=='new_file': (tmp_path/'best_adapter/adapter_model.safetensors').write_bytes(b'other weights')
    if change=='missing_file': (tmp_path/'best_adapter/adapter_model.bin').unlink()
    with pytest.raises(ValueError): verify_selection(tmp_path)


def test_wrong_method_cannot_be_sealed_under_another_label(tmp_path):
    from src.project_artifacts import seal_selection
    selected_run(tmp_path)
    path=tmp_path/'best_adapter/adapter_config.json'
    body=json.loads(path.read_text());body['peft_type']='MELORA';path.write_text(json.dumps(body))
    with pytest.raises(ValueError,match='method'):
        seal_selection(tmp_path,{'best_metric':.8,'metric':'accuracy','global_step':10})


def test_selection_is_portable_when_run_directory_moves(tmp_path):
    import shutil
    from src.project_artifacts import seal_selection,verify_selection
    run=tmp_path/'run';run.mkdir();selected_run(run)
    seal_selection(run,{'best_metric':.8,'metric':'accuracy','global_step':10})
    shutil.move(str(run),str(tmp_path/'moved'))
    config,selection=verify_selection(tmp_path/'moved')
    assert config['method']=='lora' and selection['best_metric']==.8


@pytest.mark.parametrize('module',['src.project_evaluate','extended_benmark.evaluate'])
def test_evaluator_rejects_tampering_before_touching_heldout_data(monkeypatch,tmp_path,module):
    import importlib,sys
    from src.project_artifacts import seal_selection
    evaluator=importlib.import_module(module)
    selected_run(tmp_path)
    seal_selection(tmp_path,{'best_metric':.8,'metric':'accuracy','global_step':10})
    (tmp_path/'best_adapter/adapter_model.bin').write_bytes(b'swapped adapter')
    def forbidden(*a,**k): raise AssertionError('Held-out data accessed before provenance check')
    monkeypatch.setattr(evaluator,'prepare_data',forbidden)
    monkeypatch.setattr(sys,'argv',['evaluate','--run-dir',str(tmp_path)])
    with pytest.raises(ValueError,match='adapter files changed'): evaluator.main()
