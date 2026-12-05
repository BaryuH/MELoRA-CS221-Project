"""Pilot failure must prevent expensive main runs on Kaggle."""
from pathlib import Path
import subprocess
import sys
import pytest

from scripts.kaggle_glue_benchmark import run_training, stream_command


def test_failed_pilot_never_starts_main(tmp_path):
    completed = []

    def execute(args, name):
        if name == 'pilot-sst2-melora':
            raise RuntimeError('pilot failed')
        completed.append(name)

    with pytest.raises(RuntimeError, match='pilot failed'):
        run_training('python', tmp_path, execute)
    assert completed == ['pilot-sst2-lora']


def test_successful_pilot_runs_each_glue_pair(tmp_path):
    launched = []
    run_training('python', tmp_path, lambda args, name: launched.append((args, name)))
    assert [name for _, name in launched[:2]] == ['pilot-sst2-lora', 'pilot-sst2-melora']
    assert {name for _, name in launched[2:]} == {
        f'{task}-{method}' for task in ('sst2', 'mrpc', 'stsb', 'cola') for method in ('lora', 'melora')
    }
    assert len(launched) == 10
    for args, name in launched:
        assert args[args.index('--seed') + 1] == '42'
        assert args[args.index('--batch-size') + 1] == '8'
        assert args[args.index('--max-length') + 1] == '256'
        assert args[args.index('--precision') + 1] == 'fp16'
        assert args[args.index('--gradient-accumulation-steps') + 1] == ('8' if name.startswith('cola-') else '16')
        assert Path(args[args.index('--output-dir') + 1]) == tmp_path / name
        if not name.startswith('pilot-'):
            expected={'sst2':1000,'mrpc':100,'stsb':150,'cola':300}
            task=args[args.index('--task')+1]
            assert int(args[args.index('--max-steps')+1])==expected[task]
            assert '--epochs' not in args
            assert args[args.index('--precision')+1]=='fp16'


def test_stream_command_saves_output_and_propagates_failure(tmp_path, capsys):
    log = tmp_path / 'run.log'
    with pytest.raises(subprocess.CalledProcessError):
        stream_command([sys.executable, '-u', '-c',
                        'import sys; print("step 2/10 epoch 0.2"); sys.exit(3)'],
                       log, tmp_path, None)
    assert 'step 2/10 epoch 0.2' in log.read_text(encoding='utf-8')
    assert 'step 2/10 epoch 0.2' in capsys.readouterr().out
