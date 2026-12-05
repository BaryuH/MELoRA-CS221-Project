"""The default CLI must resolve the agreed per-task full training budget."""
import sys
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from src import project_train


@pytest.mark.parametrize('task,epochs,batch,lr',[
    ('sst2',60,128,5e-4),('mrpc',30,128,4e-4),('stsb',40,128,4e-4),('cola',80,64,4e-4)])
def test_main_cli_resolves_the_per_task_training_budget(monkeypatch,task,epochs,batch,lr):
    monkeypatch.setattr(sys,'argv',['train','--task',task,'--method','lora','--output-dir','unused',
        '--model-revision','a'*40,'--dataset-revision','b'*40])
    args=project_train.parse_args()
    assert args.epochs==epochs
    assert args.batch_size*args.gradient_accumulation_steps==batch
    assert args.max_length==256 and args.precision=='fp16' and args.learning_rate==lr


@pytest.mark.parametrize('dataset',['vsfc','review'])
@pytest.mark.parametrize('model',['phobert-base','phobert-base-v2','xlm-roberta-base'])
def test_vietnamese_cli_resolves_5_epochs_and_256_max_length(monkeypatch,dataset,model):
    from extended_benmark import train as vn_train
    monkeypatch.setattr(sys,'argv',['train','--dataset',dataset,'--model',model,'--method','melora',
        '--output-dir','unused','--model-revision','a'*40])
    args=vn_train.parse_args()
    assert args.epochs==5.0 and args.max_length==256 and args.precision=='fp16'
    assert args.batch_size*args.gradient_accumulation_steps==32


@pytest.mark.parametrize('phase,jobs',[('pilot',12),('main',36)])
def test_extended_launcher_forwards_the_complete_vietnamese_matrix(tmp_path,phase,jobs):
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path(shutil.which('bash') or '/missing')
    if not bash.is_file(): pytest.skip('Bash unavailable')
    scripts=tmp_path/'scripts';scripts.mkdir()
    for name in ['run_extended_suite.sh','run_extended.sh']:
        shutil.copyfile(Path('scripts')/name,scripts/name)
    fake=tmp_path/'fake-python'
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n')
    fake.chmod(0o755)
    log=tmp_path/'calls.txt'
    result=subprocess.run([str(bash),'scripts/run_extended_suite.sh',phase],cwd=tmp_path,
        env={**os.environ,'PYTHON':str(fake),'COMMAND_LOG':str(log)},capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    import shlex
    calls=[shlex.split(line) for line in log.read_text().splitlines()]
    assert len(calls)==jobs
    def flag(args,name): return args[args.index(name)+1]
    assert {(flag(c,'--dataset'),flag(c,'--model'),flag(c,'--method'),int(flag(c,'--seed'))) for c in calls}=={
        (d,b,m,s) for d in ['vsfc','review'] for b in ['phobert-base','phobert-base-v2','xlm-roberta-base']
        for m in ['lora','melora'] for s in ([42] if phase=='pilot' else [42,43,44])}
    for call in calls:
        assert flag(call,'--precision')=='fp16'
        assert ('--max-steps' in call)==(phase=='pilot')


def test_cpu_smoke_can_explicitly_use_fp32_and_override_budget(monkeypatch):
    monkeypatch.setattr(sys,'argv',['train','--task','mrpc','--method','melora','--output-dir','unused',
        '--model-revision','a'*40,'--dataset-revision','b'*40,'--precision','fp32',
        '--epochs','1','--batch-size','2','--gradient-accumulation-steps','1','--max-length','16'])
    args=project_train.parse_args()
    assert (args.precision,args.epochs,args.batch_size,args.gradient_accumulation_steps,args.max_length)==('fp32',1,2,1,16)


def test_vietnamese_models_match_the_three_backbones_in_scope():
    from extended_benmark.train import MODELS
    assert set(MODELS.values())=={'vinai/phobert-base','vinai/phobert-base-v2','FacebookAI/xlm-roberta-base'}


@pytest.mark.parametrize('phase,jobs',[('pilot',8),('quick',8),('main',24)])
def test_glue_launcher_forwards_the_complete_job_matrix(tmp_path,phase,jobs):
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path(shutil.which('bash') or '/missing')
    if not bash.is_file(): pytest.skip('Bash unavailable')
    scripts=tmp_path/'scripts';scripts.mkdir()
    for name in ['run_glue_suite.sh','run_main.sh']:
        shutil.copyfile(Path('scripts')/name,scripts/name)
    fake=tmp_path/'fake-python'
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n')
    fake.chmod(0o755)
    log=tmp_path/'calls.txt'
    result=subprocess.run([str(bash),'scripts/run_glue_suite.sh',phase],cwd=tmp_path,
        env={**os.environ,'PYTHON':str(fake),'COMMAND_LOG':str(log)},capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    import shlex
    calls=[shlex.split(line) for line in log.read_text().splitlines()]
    assert len(calls)==jobs
    def flag(args,name): return args[args.index(name)+1]
    assert {(flag(c,'--task'),flag(c,'--method'),int(flag(c,'--seed'))) for c in calls}=={
        (t,m,s) for t in ['sst2','mrpc','stsb','cola'] for m in ['lora','melora']
        for s in ([42] if phase in ('pilot','quick') else [42,43,44])}
    for call in calls:
        assert flag(call,'--precision')=='fp16'
        assert ('--max-steps' in call)==(phase in ('pilot','quick'))
        if phase=='pilot': assert flag(call,'--max-steps')=='100'
        if phase=='quick':
            expected={'sst2':1000,'mrpc':100,'stsb':150,'cola':300}
            assert int(flag(call,'--max-steps'))==expected[flag(call,'--task')]
            assert '/quick/' in flag(call,'--output-dir').replace('\\','/')


@pytest.mark.parametrize('module',['src.project_train','extended_benmark.train'])
def test_two_visible_gpus_fail_before_downloads_or_creating_a_run(monkeypatch,tmp_path,module):
    import importlib
    runner=importlib.import_module(module)
    monkeypatch.setenv('WORLD_SIZE','1')
    monkeypatch.setattr(runner.torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(runner.torch.cuda,'device_count',lambda:2)
    argv=['train','--method','lora','--output-dir',str(tmp_path/'run'),'--model-revision','a'*40]
    argv+=['--task','sst2','--dataset-revision','b'*40] if module.startswith('src.') else ['--dataset','vsfc','--model','phobert-base']
    monkeypatch.setattr(sys,'argv',argv)
    def forbidden(*a,**k): raise AssertionError('Downloaded before checking the GPU topology')
    monkeypatch.setattr(runner.AutoTokenizer,'from_pretrained',forbidden)
    with pytest.raises(RuntimeError,match='one visible GPU'): runner.main()
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('model',['FacebookAI/roberta-base','FacebookAI/xlm-roberta-base'])
def test_main_cli_accepts_glue_backbones_and_rejects_others(monkeypatch,model):
    base=['train','--task','sst2','--method','lora','--output-dir','unused','--model-revision','a'*40,'--dataset-revision','b'*40]
    monkeypatch.setattr(sys,'argv',base+['--model',model])
    assert project_train.parse_args().model==model
    monkeypatch.setattr(sys,'argv',base)
    assert project_train.parse_args().model=='FacebookAI/roberta-base'
    monkeypatch.setattr(sys,'argv',base+['--model','vinai/phobert-base'])
    with pytest.raises(SystemExit):
        project_train.parse_args()
