"""Submit at most one private Kaggle pilot and safely collect its output.

All Kaggle side effects and state transitions are serialized by an OS lock.
An interrupted or failed submit is uncertain: never submit that ID again.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / '.tools' / 'kaggle-benchmark'
CLI = ROOT / '.tools' / 'kaggle-cli' / 'bin' / 'kaggle.exe'


class Busy(Exception):
    pass


class ProcessLock:
    def __init__(self, path):
        self.path = path
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, 'a+b')
        self.file.seek(0, os.SEEK_END)
        if self.file.tell() == 0:
            self.file.write(b'0')
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            self.file = None
            raise Busy('Another process holds the benchmark lock') from exc
        return self

    def __exit__(self, *unused):
        if os.name == 'nt':
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


def save_state(directory, state):
    temp = directory / ('state-' + uuid.uuid4().hex + '.tmp')
    with temp.open('x', encoding='utf-8') as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, directory / 'state.json')


def kaggle(args):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / '.tools' / 'kaggle-cli')
    env['KAGGLE_API_TOKEN'] = str(ROOT / '.tools' / 'kaggle-auth' / 'access_token')
    return subprocess.run([str(CLI), *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)


def advance(directory=STATE_DIR, invoke=kaggle):
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessLock(directory / 'benchmark.lock'):
        state_path = directory / 'state.json'
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding='utf-8'))
        else:
            slug = 'melora-t4-pilot-' + uuid.uuid4().hex
            state = {'schema': 1, 'kernel': 'huyphamnguyen/' + slug, 'phase': 'PREPARED'}
            save_state(directory, state)
        if state['phase'] == 'PREPARED':
            package = directory / 'submission'
            package.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / 'scripts' / 'kaggle_t4_pilot.py', package / 'pilot.py')
            metadata = {'id': state['kernel'], 'title': 'MELoRA T4 pilot ' + state['kernel'].split('-')[-1],
                        'code_file': 'pilot.py', 'language': 'python', 'kernel_type': 'script',
                        'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
            (package / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
            state['phase'] = 'SUBMITTING'
            save_state(directory, state)
            try:
                result = invoke(['kernels', 'push', '-p', str(package), '--accelerator', 'NvidiaTeslaT4'])
            except (OSError, subprocess.SubprocessError):
                return state
            if result.returncode == 0:
                state['phase'] = 'SUBMITTED'
                save_state(directory, state)
            return state
        if state['phase'] in ('SUBMITTING', 'SUBMITTED', 'QUEUED', 'RUNNING'):
            try:
                result = invoke(['kernels', 'status', state['kernel']])
            except (OSError, subprocess.SubprocessError):
                return state
            match = re.search(r'KernelWorkerStatus\.([A-Z_]+)', result.stdout) if result.returncode == 0 else None
            if not match:
                return state
            remote = match.group(1)
            if remote in ('QUEUED', 'RUNNING'):
                state['phase'] = remote
            elif remote == 'COMPLETE':
                state['phase'] = 'READY_TO_COLLECT'
            elif remote in ('ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELLED'):
                state['phase'] = 'FAILED_READY_TO_COLLECT'
                state['remote_status'] = remote
            else:
                state['remote_status'] = remote
            save_state(directory, state)
        if state['phase'] == 'FAILED_READY_TO_COLLECT':
            log = directory / ('failure-' + uuid.uuid4().hex + '.log')
            state['failure_log'] = str(log)
            state['phase'] = 'FAILED_COLLECTING_LOG'
            save_state(directory, state)
            try:
                result = invoke(['kernels', 'logs', state['kernel']])
            except (OSError, subprocess.SubprocessError):
                return state
            if result.returncode == 0:
                with log.open('x', encoding='utf-8') as f:
                    f.write(result.stdout)
                    f.flush()
                    os.fsync(f.fileno())
                state['phase'] = 'FAILED_LOG_CAPTURED'
            else:
                state['phase'] = 'FAILED_LOG_UNAVAILABLE'
            save_state(directory, state)
        if state['phase'] == 'READY_TO_COLLECT':
            target = directory / ('output-' + uuid.uuid4().hex)
            target.mkdir()
            state['output_dir'] = str(target)
            state['phase'] = 'COLLECTING'
            save_state(directory, state)
            try:
                result = invoke(['kernels', 'output', state['kernel'], '-p', str(target)])
            except (OSError, subprocess.SubprocessError):
                return state
            if result.returncode == 0:
                state['phase'] = 'COLLECTED'
            else:
                state['phase'] = 'COLLECTION_FAILED'
            save_state(directory, state)
        return state


def main():
    try:
        state = advance()
    except Busy as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(state, indent=2))
    return 0 if state['phase'] not in (
        'SUBMITTING', 'COLLECTING', 'COLLECTION_FAILED',
        'FAILED_READY_TO_COLLECT', 'FAILED_COLLECTING_LOG',
        'FAILED_LOG_CAPTURED', 'FAILED_LOG_UNAVAILABLE',
    ) else 1


if __name__ == '__main__':
    sys.exit(main())
