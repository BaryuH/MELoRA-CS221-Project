import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from scripts import kaggle_pilot_launcher as launcher


class Result:
    def __init__(self, returncode, stdout=''):
        self.returncode = returncode
        self.stdout = stdout


def test_unknown_submit_is_never_repeated(tmp_path):
    calls = []

    def invoke(args):
        calls.append(args)
        if args[1] == 'push':
            raise subprocess.TimeoutExpired(args, 1)
        return Result(1)

    first = launcher.advance(tmp_path, invoke)
    assert first['phase'] == 'SUBMITTING'
    assert launcher.advance(tmp_path, invoke) == first
    assert [call[1] for call in calls] == ['push', 'status']
    assert json.loads((tmp_path / 'state.json').read_text())['kernel'] == first['kernel']


def test_crash_after_remote_acceptance_only_checks_status(tmp_path):
    def crash(args):
        assert args[1] == 'push'
        raise SystemExit('simulated abrupt exit')

    with pytest.raises(SystemExit):
        launcher.advance(tmp_path, crash)
    calls = []

    def status(args):
        calls.append(args)
        return Result(0, 'has status "KernelWorkerStatus.RUNNING"')

    state = launcher.advance(tmp_path, status)
    assert state['phase'] == 'RUNNING'
    assert [call[1] for call in calls] == ['status']


def test_competing_process_cannot_submit(tmp_path):
    marker = tmp_path / 'locked'
    code = '''from pathlib import Path\nimport sys,time\nfrom scripts.kaggle_pilot_launcher import ProcessLock\nwith ProcessLock(Path(sys.argv[1]) / "benchmark.lock"):\n Path(sys.argv[2]).write_text("locked")\n time.sleep(30)\n'''
    # A Windows venv shim has a different PID from its child; terminate the actual lock holder.
    interpreter = sys._base_executable if os.name == 'nt' else sys.executable
    process = subprocess.Popen([interpreter, '-c', code, str(tmp_path), str(marker)], cwd=launcher.ROOT)
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail('lock holder exited unexpectedly')
            time.sleep(0.05)
        assert marker.exists()
        with pytest.raises(launcher.Busy):
            launcher.advance(tmp_path, lambda args: pytest.fail('must not invoke Kaggle'))
        assert not (tmp_path / 'state.json').exists()
    finally:
        process.terminate()
        process.wait(timeout=10)
    # OS releases the lock when the holder dies.
    with launcher.ProcessLock(tmp_path / 'benchmark.lock'):
        pass


def test_complete_collects_once_without_resubmission(tmp_path):
    calls = []

    def invoke(args):
        calls.append(args)
        if args[1] == 'status':
            return Result(0, 'has status "KernelWorkerStatus.COMPLETE"')
        return Result(0)

    assert launcher.advance(tmp_path, invoke)['phase'] == 'SUBMITTED'
    final = launcher.advance(tmp_path, invoke)
    assert final['phase'] == 'COLLECTED'
    assert Path(final['output_dir']).is_dir()
    assert launcher.advance(tmp_path, invoke) == final
    assert [call[1] for call in calls] == ['push', 'status', 'output']


def test_failed_job_collects_log_once_under_lock(tmp_path):
    calls = []

    def invoke(args):
        calls.append(args)
        if args[1] == 'status':
            return Result(0, 'has status "KernelWorkerStatus.ERROR"')
        if args[1] == 'logs':
            with pytest.raises(launcher.Busy):
                launcher.advance(tmp_path, lambda _: pytest.fail('lock must be held'))
            return Result(0, 'training failed\\n')
        return Result(0)

    launcher.advance(tmp_path, invoke)
    state = launcher.advance(tmp_path, invoke)
    assert state['phase'] == 'FAILED_LOG_CAPTURED'
    assert state['remote_status'] == 'ERROR'
    assert Path(state['failure_log']).read_text() == 'training failed\\n'
    assert launcher.advance(tmp_path, invoke) == state
    assert [call[1] for call in calls] == ['push', 'status', 'logs']


def test_crash_collecting_failure_log_does_not_repeat(tmp_path):
    def invoke(args):
        if args[1] == 'status':
            return Result(0, 'has status "KernelWorkerStatus.ERROR"')
        if args[1] == 'logs':
            raise SystemExit('simulated crash during log capture')
        return Result(0)

    launcher.advance(tmp_path, invoke)
    with pytest.raises(SystemExit):
        launcher.advance(tmp_path, invoke)
    state = launcher.advance(tmp_path, lambda _: pytest.fail('must not repeat capture or submit'))
    assert state['phase'] == 'FAILED_COLLECTING_LOG'
    assert state['remote_status'] == 'ERROR'
