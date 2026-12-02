import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts import kaggle_extended_launcher as launcher


class Result:
    def __init__(self, code=0, stdout='Kernel version successfully pushed.'):
        self.returncode = code
        self.stdout = stdout


def test_collect_allows_time_for_large_artifacts(monkeypatch):
    timeouts = []
    def run(*args, **kwargs):
        timeouts.append(kwargs['timeout'])
        return Result()
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    launcher.kaggle(['kernels', 'output', 'owner/kernel', '-p', 'output'])
    launcher.kaggle(['kernels', 'status', 'owner/kernel'])
    assert timeouts == [1800, 180]


def test_payload_metadata_and_repeat_submission(tmp_path):
    runner = tmp_path / 'runner.py'
    runner.write_text('print(JOB_SETTINGS)\n', encoding='utf-8')
    calls = []
    def invoke(args):
        calls.append(args)
        return Result()
    job = launcher.submit('pilot', 'all', directory=tmp_path, invoke=invoke, runner=runner)
    assert launcher.submit('pilot', 'all', directory=tmp_path, invoke=invoke, runner=runner) == job
    assert len(calls) == 1
    assert calls[0][-2:] == ['--accelerator', 'NvidiaTeslaT4']
    package = Path(job['package'])
    payload = (package / 'payload.py').read_text(encoding='utf-8')
    settings = {'phase': 'pilot', 'model': 'all', 'source_commit': launcher.SOURCE_COMMIT, 'run_id': job['run_id']}
    assert payload == 'JOB_SETTINGS = ' + repr(settings) + '\nprint(JOB_SETTINGS)\n'
    metadata = json.loads((package / 'kernel-metadata.json').read_text())
    assert metadata['id'] == job['kernel']
    assert metadata['id'].split('/', 1)[1] == metadata['title'].lower().replace(' ', '-')
    assert metadata['code_file'] == 'payload.py'
    assert metadata['is_private'] and metadata['enable_gpu'] and metadata['enable_internet']


@pytest.mark.parametrize('failure', [Result(1), subprocess.TimeoutExpired('push', 1), OSError('offline')])
def test_failed_or_uncertain_push_is_never_repeated(tmp_path, failure):
    runner = tmp_path / 'runner.py'
    runner.write_text('pass\n')
    calls = []
    def invoke(args):
        calls.append(args)
        if isinstance(failure, Exception):
            raise failure
        return failure
    job = launcher.submit('pilot', 'all', directory=tmp_path, invoke=invoke, runner=runner)
    assert job['status'] == ('SUBMITTING' if isinstance(failure, Exception) else 'SUBMISSION_UNCONFIRMED')
    assert launcher.submit('pilot', 'all', directory=tmp_path, invoke=invoke, runner=runner) == job
    assert len(calls) == 1
    assert json.loads((tmp_path / 'state.json').read_text())['jobs']['pilot'] == job


def test_success_exit_with_kaggle_error_is_not_a_confirmed_push(tmp_path):
    runner = tmp_path / 'runner.py'
    runner.write_text('pass\n')
    job = launcher.submit('pilot', 'all', directory=tmp_path, runner=runner,
                          invoke=lambda _: Result(stdout='Kernel push error: limit reached'))
    assert job['status'] == 'SUBMISSION_UNCONFIRMED'
    assert 'limit reached' in job['push_response']
    assert launcher.submit('pilot', 'all', directory=tmp_path, runner=runner,
                           invoke=lambda _: pytest.fail('must not repeat uncertain push')) == job


def test_retry_gpu_limit_requires_explicit_rejection_and_stops_on_uncertainty(tmp_path):
    key = launcher.job_key('main', launcher.MODELS[0])
    launcher.save_state(tmp_path, {'schema': 1, 'jobs': {key: {
        'status': 'PENDING_GPU_SLOT', 'package': str(tmp_path)}}})
    limited = launcher.retry_gpu_limit(launcher.MODELS[0], tmp_path,
        lambda _: Result(stdout='Kernel push error: Maximum batch GPU session count of 2 reached.'))
    assert limited['status'] == 'PENDING_GPU_SLOT'
    uncertain = launcher.retry_gpu_limit(launcher.MODELS[0], tmp_path, lambda _: Result(stdout='unexpected'))
    assert uncertain['status'] == 'SUBMISSION_UNCONFIRMED'
    with pytest.raises(ValueError, match='not awaiting'):
        launcher.retry_gpu_limit(launcher.MODELS[0], tmp_path, lambda _: pytest.fail('unexpected retry'))


def test_retry_gpu_limit_confirms_accepted_push(tmp_path):
    key = launcher.job_key('main', launcher.MODELS[0])
    launcher.save_state(tmp_path, {'schema': 1, 'jobs': {key: {
        'status': 'PENDING_GPU_SLOT', 'package': str(tmp_path)}}})
    job = launcher.retry_gpu_limit(launcher.MODELS[0], tmp_path, lambda _: Result())
    assert job['status'] == 'SUBMITTED'


def test_process_lock_rejects_competitor(tmp_path):
    marker = tmp_path / 'ready'
    code = ('import sys,time; from pathlib import Path; '
            'from scripts.kaggle_pilot_launcher import ProcessLock; '
            'lock=ProcessLock(Path(sys.argv[1])); lock.__enter__(); '
            'Path(sys.argv[2]).touch(); time.sleep(30)')
    proc = subprocess.Popen([sys.executable, '-c', code, str(tmp_path / 'benchmark.lock'), str(marker)])
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(.05)
        assert marker.exists()
        with pytest.raises(launcher.Busy):
            launcher.submit('pilot', 'all', directory=tmp_path, invoke=lambda _: pytest.fail('push called'))
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_status_and_collect_are_explicit_and_no_overwrite(tmp_path):
    runner = tmp_path / 'runner.py'
    runner.write_text('pass\n')
    calls = []
    def invoke(args):
        calls.append(args)
        if args[1] == 'status':
            return Result(stdout='KernelWorkerStatus.COMPLETE')
        return Result()
    job = launcher.submit('pilot', 'all', directory=tmp_path, invoke=invoke, runner=runner)
    assert launcher.status('pilot', 'all', directory=tmp_path, invoke=invoke)['status'] == 'READY_TO_COLLECT'
    collected = launcher.collect('pilot', 'all', directory=tmp_path, invoke=invoke)
    assert collected['status'] == 'COLLECTED'
    assert Path(collected['output_dir']).is_dir()
    assert launcher.collect('pilot', 'all', directory=tmp_path, invoke=invoke) == collected
    assert launcher.submit('pilot', 'all', directory=tmp_path, invoke=invoke, runner=runner) == collected
    assert job['run_id'] == collected['run_id']
    assert [call[1] for call in calls] == ['push', 'status', 'output']


def test_status_failure_is_not_reported_as_a_success(tmp_path):
    runner = tmp_path / 'runner.py'
    runner.write_text('pass\n')
    launcher.submit('pilot', 'all', directory=tmp_path, invoke=lambda _: Result(), runner=runner)
    with pytest.raises(RuntimeError, match='status lookup failed'):
        launcher.status('pilot', 'all', directory=tmp_path, invoke=lambda _: Result(1))


def test_main_requires_evaluated_pilot(tmp_path):
    runner = tmp_path / 'runner.py'
    runner.write_text('pass\n')
    with pytest.raises(ValueError):
        launcher.submit('main', launcher.MODELS[0], directory=tmp_path, invoke=lambda _: pytest.fail('push called'), runner=runner)


def test_main_checks_collected_pilot_matrix_and_identity(tmp_path):
    output = tmp_path / 'output'
    output.mkdir()
    runner = tmp_path / 'runner.py'
    runner.write_text('pass\n')
    pilot = {'status': 'COLLECTED', 'run_id': 'pilot-id', 'output_dir': str(output)}
    launcher.save_state(tmp_path, {'schema': 1, 'jobs': {'pilot': pilot}})
    status = {'phase': 'pilot', 'model': 'all', 'run_id': 'pilot-id',
              'source_commit': launcher.SOURCE_COMMIT, 'status': 'complete', 'completed_runs': 12}
    (output / 'status.json').write_text(json.dumps(status))
    report = [{'dataset': dataset, 'model': model, 'method': method, 'seed': 42,
               'runtime': {'total_seconds': 2}, 'global_step': 1}
              for dataset in ('vsfc', 'review') for model in launcher.MODELS
              for method in ('lora', 'melora')]
    report_path = output / 'pilot-summary.json'
    report_path.write_text(json.dumps(report))
    report[-1] = report[0]
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        launcher.submit('main', launcher.MODELS[0], report_path, tmp_path,
                        lambda _: pytest.fail('push called'), runner)
    report[-1] = {'dataset': 'review', 'model': launcher.MODELS[-1], 'method': 'melora',
                  'seed': 42, 'runtime': {'total_seconds': 2}, 'global_step': 1}
    report_path.write_text(json.dumps(report))
    job = launcher.submit('main', launcher.MODELS[0], report_path, tmp_path, lambda _: Result(), runner)
    assert job['status'] == 'SUBMITTED'
    assert job['pilot_report'] == str(report_path.resolve())


def test_summary_recovery_validates_pilot_without_claiming_full_collection(tmp_path):
    run_dir = tmp_path / 'runs' / 'pilot-id'
    run_dir.mkdir(parents=True)
    pilot = {'status': 'COLLECTION_FAILED', 'remote_status': 'COMPLETE', 'run_id': 'pilot-id',
             'kernel': 'owner/pilot'}
    launcher.save_state(tmp_path, {'schema': 1, 'jobs': {'pilot': pilot}})
    def invoke(args):
        output = Path(args[args.index('-p') + 1]) / 'extended-benchmark'
        output.mkdir()
        status = {'phase': 'pilot', 'model': 'all', 'run_id': 'pilot-id',
                  'source_commit': launcher.SOURCE_COMMIT, 'status': 'complete', 'completed_runs': 12}
        report = [{'dataset': dataset, 'model': model, 'method': method, 'seed': 42,
                   'runtime': {'total_seconds': 2}, 'global_step': 8}
                  for dataset in ('vsfc', 'review') for model in launcher.MODELS
                  for method in ('lora', 'melora')]
        (output / 'status.json').write_text(json.dumps(status))
        (output / 'pilot-summary.json').write_text(json.dumps(report))
        return Result()
    job = launcher.collect_summary(tmp_path, invoke)
    assert job['status'] == 'COLLECTION_FAILED'
    assert job['summary_status'] == 'COLLECTED'
    report_path = Path(job['summary_output_dir']) / 'extended-benchmark' / 'pilot-summary.json'
    assert launcher.require_pilot(launcher.load_state(tmp_path), report_path) == str(report_path.resolve())
    assert launcher.collect_summary(tmp_path, lambda _: pytest.fail('must not collect twice')) == job


def test_summary_recovery_does_not_accept_incomplete_output(tmp_path):
    (tmp_path / 'runs' / 'pilot-id').mkdir(parents=True)
    launcher.save_state(tmp_path, {'schema': 1, 'jobs': {'pilot': {
        'status': 'COLLECTION_FAILED', 'remote_status': 'COMPLETE', 'run_id': 'pilot-id', 'kernel': 'owner/pilot'}}})
    with pytest.raises(OSError):
        launcher.collect_summary(tmp_path, lambda _: Result())
    assert launcher.load_state(tmp_path)['jobs']['pilot']['summary_status'] == 'COLLECTION_FAILED'
