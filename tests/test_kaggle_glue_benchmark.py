"""Pilot failure must prevent expensive main runs on Kaggle."""
from pathlib import Path

import pytest

from scripts.kaggle_glue_benchmark import run_training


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
        assert Path(args[args.index('--output-dir') + 1]) == tmp_path / name
        if not name.startswith('pilot-'):
            assert args[args.index('--epochs') + 1] == '3'
