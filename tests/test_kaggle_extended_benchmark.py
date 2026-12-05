"""Coverage for the standalone Vietnamese Kaggle runner contract."""
import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import kaggle_extended_benchmark as job


def settings(phase='pilot', model='all'):
    return {'phase': phase, 'model': model, 'source_commit': job.SOURCE_COMMIT, 'run_id': 'test-run'}


def artifacts(args):
    def arg(name):
        return args[args.index(name) + 1]
    path = Path(arg('--output-dir'))
    path.mkdir(parents=True)
    runtime = {key: 1 for key in ('training_seconds', 'optimization_seconds', 'internal_eval_seconds',
                                  'total_seconds', 'peak_allocated_bytes', 'peak_reserved_bytes')}
    config = {'dataset': arg('--dataset'), 'model': arg('--model'), 'method': arg('--method'),
              'seed': int(arg('--seed')), 'global_step': 8, 'actual_epochs': 0.1,
              'adapter': {'rank': int(arg('--rank')), 'blocks': int(arg('--num-blocks')),
                          'effective_scaling': 16 / int(arg('--rank'))},
              'runtime': runtime, 'parameter_counts': {'trainable': 10},
              'data': {'counts': {'train': 64}}, 'effective_batch_size': 32}
    (path / 'resolved_config.json').write_text(json.dumps(config), encoding='utf-8')
    (path / 'selection.json').write_text(json.dumps({'best_metric': 0.5}), encoding='utf-8')
    (path / 'history.jsonl').write_text(json.dumps({'eval_loss': 0.3}) + '\n', encoding='utf-8')


@pytest.mark.parametrize(('phase', 'model'), [('pilot', 'all')] + [('main', model) for model in job.MODEL_REVISIONS])
def test_matrix_and_training_arguments(tmp_path, phase, model):
    calls, verified = [], []
    def execute(args, name):
        calls.append((args, name))
        artifacts(args)
    result = job.run_training('python', tmp_path, settings(phase, model), execute,
                              lambda path, name: verified.append((path, name)))
    models = job.MODEL_REVISIONS if phase == 'pilot' else (model,)
    seeds = (42,)
    expected = {(dataset, model, method, rank, blocks, seed)
                for dataset, model, (method, rank, blocks), seed in
                itertools.product(job.DATASETS, models, job.CONFIGS, seeds)}
    assert {(r['dataset'], r['model'], r['method'], r['rank'], r['blocks'], r['seed']) for r in result} == expected
    assert len(calls) == len(verified) == len(result) == (42 if phase == 'pilot' else 14)
    for args, name in calls:
        def arg(key):
            return args[args.index(key) + 1]
        assert args[1:4] == ['-u', '-m', 'extended_benmark.train']
        assert arg('--model-revision') == job.MODEL_REVISIONS[arg('--model')]
        for key, value in {'--epochs': '30', '--batch-size': '8', '--gradient-accumulation-steps': '4',
                           '--max-length': '256', '--precision': 'fp16'}.items():
            assert arg(key) == value
        assert ('--max-steps' in args) == (phase == 'pilot')
        if phase == 'pilot':
            assert arg('--max-steps') == '8'
        assert Path(arg('--output-dir')) == tmp_path / phase / name
        assert not any('evaluate' in item for item in args)


def test_pilot_failure_stops_following_runs(tmp_path):
    calls = []
    def execute(args, name):
        calls.append(name)
        if len(calls) == 2:
            raise RuntimeError('training failed')
        artifacts(args)
    with pytest.raises(RuntimeError, match='training failed'):
        job.run_training('python', tmp_path, settings(), execute, lambda *_: None)
    assert len(calls) == 2


def test_failed_seal_stops_before_next_training(tmp_path):
    calls = []
    def execute(args, name):
        calls.append(name)
        artifacts(args)
    def verify(*_):
        raise subprocess.CalledProcessError(1, 'verify')
    with pytest.raises(subprocess.CalledProcessError):
        job.run_training('python', tmp_path, settings(), execute, verify)
    assert len(calls) == 1


def test_nonfinite_artifacts_stop_pilot(tmp_path):
    def execute(args, name):
        artifacts(args)
        path = Path(args[args.index('--output-dir') + 1]) / 'history.jsonl'
        path.write_text('{"eval_loss": NaN}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Non-finite'):
        job.run_training('python', tmp_path, settings(), execute, lambda *_: None)


def test_stream_logs_and_propagates_failure(tmp_path, capsys):
    log = tmp_path / 'run.log'
    with pytest.raises(subprocess.CalledProcessError):
        job.stream_command([sys.executable, '-u', '-c', 'import sys; print("training step"); sys.exit(3)'],
                           log, tmp_path, None)
    assert 'training step' in log.read_text(encoding='utf-8')
    assert 'training step' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        job.stream_command([sys.executable, '-c', 'pass'], log, tmp_path, None)


@pytest.mark.parametrize('bad', [settings('pilot', 'phobert-base'), settings('main', 'all'),
                                 {**settings(), 'source_commit': 'bad'}, {**settings(), 'run_id': ''}])
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        job.validate_settings(bad)
