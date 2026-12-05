"""Submit and collect the extended benchmark without retrying uncertain pushes."""
import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.kaggle_pilot_launcher import Busy, ProcessLock, save_state

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / '.tools' / 'kaggle-extended-rank-benchmark'
RUNNER = ROOT / 'scripts' / 'kaggle_extended_benchmark.py'
SOURCE_COMMIT = '3ea4934a13bfdb5d9645a8495d0a190224f55ed2'
MODELS = ('phobert-base', 'phobert-base-v2', 'xlm-roberta-base')
CONFIGS = (('lora', 8, 1), ('melora', 8, 2), ('melora', 8, 4),
           ('melora', 8, 8), ('melora', 4, 2), ('melora', 2, 4), ('melora', 1, 8))
OWNER = 'huyphamnguyen'


def kaggle(args):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / '.tools' / 'kaggle-cli')
    env['KAGGLE_API_TOKEN'] = str(ROOT / '.tools' / 'kaggle-auth' / 'access_token')
    timeout = 1800 if args[:2] == ['kernels', 'output'] else 180
    cli = ROOT / '.tools' / 'kaggle-cli' / 'bin' / 'kaggle.exe'
    return subprocess.run([str(cli), *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def job_key(phase, model):
    if phase == 'pilot' and model == 'all':
        return 'pilot'
    if phase == 'main' and model in MODELS:
        return 'main-' + model
    raise ValueError('Invalid phase or model')


def load_state(directory):
    path = directory / 'state.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'schema': 1, 'jobs': {}}


def require_pilot(state, report_path):
    if report_path is None:
        raise ValueError('main requires --pilot-report')
    pilot = state['jobs'].get('pilot')
    if not pilot or (pilot['status'] != 'COLLECTED' and pilot.get('summary_status') != 'COLLECTED'):
        raise ValueError('pilot artifacts or verified summary must be collected first')
    path = Path(report_path).resolve(strict=True)
    output_dir = pilot['output_dir'] if pilot['status'] == 'COLLECTED' else pilot['summary_output_dir']
    output = Path(output_dir).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(output):
        raise ValueError('pilot report must be a file in the collected pilot output')
    report = json.loads(path.read_text(encoding='utf-8'))
    summary_status = json.loads((path.parent / 'status.json').read_text(encoding='utf-8'))
    if (summary_status.get('phase') != 'pilot' or summary_status.get('model') != 'all'
            or summary_status.get('source_commit') != SOURCE_COMMIT
            or summary_status.get('run_id') != pilot['run_id']
            or summary_status.get('status') != 'complete'
            or summary_status.get('completed_runs') != 42):
        raise ValueError('pilot status does not establish completion for this source and run')
    expected = {(dataset, model, method, rank, blocks, 42)
                for dataset, model, (method, rank, blocks) in itertools.product(('vsfc', 'review'), MODELS, CONFIGS)}
    if not isinstance(report, list) or len(report) != len(expected):
        raise ValueError('pilot report must contain all 42 pilot runs')
    actual = set()
    for entry in report:
        if not isinstance(entry, dict):
            raise ValueError('invalid pilot run')
        identity = (entry.get('dataset'), entry.get('model'), entry.get('method'),
                    entry.get('rank'), entry.get('blocks'), entry.get('seed'))
        runtime = entry.get('runtime')
        if identity not in expected or identity in actual or not isinstance(runtime, dict):
            raise ValueError('invalid or duplicated pilot run')
        seconds = runtime.get('total_seconds')
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0
                or not isinstance(entry.get('global_step'), int) or entry['global_step'] <= 0):
            raise ValueError('pilot run lacks valid training measurements')
        actual.add(identity)
    if actual != expected:
        raise ValueError('pilot report has an incomplete run matrix')
    return str(path)


def submit(phase, model, report_path=None, directory=STATE_DIR, invoke=kaggle, runner=RUNNER,
           allow_unverified_pilot=False):
    key = job_key(phase, model)
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessLock(directory / 'benchmark.lock'):
        state = load_state(directory)
        if key in state['jobs']:
            return state['jobs'][key]
        report = require_pilot(state, report_path) if phase == 'main' and not allow_unverified_pilot else None
        run_id = uuid.uuid4().hex
        kernel = OWNER + '/melora-extended-' + run_id
        package = directory / 'runs' / run_id / 'submission'
        package.mkdir(parents=True, exist_ok=False)
        settings = {'phase': phase, 'model': model, 'source_commit': SOURCE_COMMIT, 'run_id': run_id}
        source = Path(runner).read_text(encoding='utf-8')
        (package / 'payload.py').write_text('JOB_SETTINGS = ' + repr(settings) + '\n' + source, encoding='utf-8')
        metadata = {'id': kernel, 'title': 'MELoRA extended ' + run_id, 'code_file': 'payload.py',
                    'language': 'python', 'kernel_type': 'script', 'is_private': True,
                    'enable_gpu': True, 'enable_internet': True, 'dataset_sources': [],
                    'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
        (package / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        job = {'phase': phase, 'model': model, 'source_commit': SOURCE_COMMIT, 'run_id': run_id,
               'kernel': kernel, 'status': 'SUBMITTING', 'package': str(package)}
        if phase == 'main' and allow_unverified_pilot:
            job['pilot_waived'] = True
        if report is not None:
            job['pilot_report'] = report
        state['jobs'][key] = job
        save_state(directory, state)
        try:
            result = invoke(['kernels', 'push', '-p', str(package), '--accelerator', 'NvidiaTeslaT4'])
        except (OSError, subprocess.SubprocessError):
            return job
        if result.returncode == 0 and re.search(r'Kernel version(?: \d+)? successfully pushed\.', result.stdout):
            job['status'] = 'SUBMITTED'
        else:
            job['status'] = 'SUBMISSION_UNCONFIRMED'
            job['push_response'] = result.stdout[-2000:]
        save_state(directory, state)
        return job


def retry_gpu_limit(model, directory=STATE_DIR, invoke=kaggle):
    """Retry only a push explicitly rejected because both GPU slots were occupied."""
    with ProcessLock(directory / 'benchmark.lock'):
        state = load_state(directory)
        job = state['jobs'].get(job_key('main', model))
        if not job or job.get('status') != 'PENDING_GPU_SLOT':
            raise ValueError('job is not awaiting a confirmed GPU-slot rejection')
        job['status'] = 'SUBMITTING'
        save_state(directory, state)
        try:
            result = invoke(['kernels', 'push', '-p', job['package'], '--accelerator', 'NvidiaTeslaT4'])
        except (OSError, subprocess.SubprocessError):
            return job
        job['push_response'] = result.stdout[-2000:]
        if result.returncode == 0 and re.search(r'Kernel version(?: \d+)? successfully pushed\.', result.stdout):
            job['status'] = 'SUBMITTED'
        elif result.returncode == 0 and 'Maximum batch GPU session count of 2 reached' in result.stdout:
            job['status'] = 'PENDING_GPU_SLOT'
        else:
            job['status'] = 'SUBMISSION_UNCONFIRMED'
        save_state(directory, state)
        return job


def status(phase, model, directory=STATE_DIR, invoke=kaggle):
    key = job_key(phase, model)
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessLock(directory / 'benchmark.lock'):
        state = load_state(directory)
        job = state['jobs'].get(key)
        if job is None:
            raise ValueError('No submission for ' + key)
        if job['status'] not in ('SUBMITTING', 'SUBMISSION_UNCONFIRMED', 'SUBMITTED', 'QUEUED', 'RUNNING'):
            return job
        try:
            result = invoke(['kernels', 'status', job['kernel']])
        except (OSError, subprocess.SubprocessError):
            return job
        if result.returncode != 0:
            raise RuntimeError(f'Kaggle status lookup failed (exit {result.returncode}); submission state unchanged')
        match = re.search(r'KernelWorkerStatus\.([A-Z_]+)', result.stdout) if result.returncode == 0 else None
        if match:
            remote = match.group(1)
            if remote in ('QUEUED', 'RUNNING'):
                job['status'] = remote
            elif remote == 'COMPLETE':
                job['status'] = 'READY_TO_COLLECT'
            elif remote in ('ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELLED'):
                job['status'] = 'FAILED'
            job['remote_status'] = remote
            save_state(directory, state)
        return job


def collect(phase, model, directory=STATE_DIR, invoke=kaggle):
    key = job_key(phase, model)
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessLock(directory / 'benchmark.lock'):
        state = load_state(directory)
        job = state['jobs'].get(key)
        if job is None:
            raise ValueError('No submission for ' + key)
        if job['status'] != 'READY_TO_COLLECT':
            return job
        target = directory / 'runs' / job['run_id'] / ('output-' + uuid.uuid4().hex)
        target.mkdir()
        job['output_dir'] = str(target.resolve())
        job['status'] = 'COLLECTING'
        save_state(directory, state)
        try:
            result = invoke(['kernels', 'output', job['kernel'], '-p', str(target)])
        except (OSError, subprocess.SubprocessError):
            return job
        job['status'] = 'COLLECTED' if result.returncode == 0 else 'COLLECTION_FAILED'
        save_state(directory, state)
        return job


def collect_summary(directory=STATE_DIR, invoke=kaggle):
    """Recover a pilot summary without claiming that all artifacts were collected."""
    with ProcessLock(directory / 'benchmark.lock'):
        state = load_state(directory)
        job = state['jobs'].get('pilot')
        if not job or job.get('remote_status') != 'COMPLETE':
            raise ValueError('pilot must be remotely complete before collecting its summary')
        if job.get('summary_status'):
            return job
        target = directory / 'runs' / job['run_id'] / ('summary-' + uuid.uuid4().hex)
        target.mkdir()
        job['summary_output_dir'] = str(target.resolve())
        job['summary_status'] = 'COLLECTING'
        save_state(directory, state)
        try:
            result = invoke(['kernels', 'output', job['kernel'], '-p', str(target), '--page-size', '100',
                             '--file-pattern', r'(^|/)(pilot-summary\.json|status\.json)$'])
            if result.returncode != 0:
                raise RuntimeError(f'Kaggle summary download failed (exit {result.returncode}): {getattr(result, "stderr", "")}')
            report = target / 'extended-benchmark' / 'pilot-summary.json'
            trial = {'jobs': {'pilot': dict(job, status='COLLECTED', output_dir=str(target))}}
            require_pilot(trial, report)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, json.JSONDecodeError):
            job['summary_status'] = 'COLLECTION_FAILED'
            save_state(directory, state)
            raise
        job['summary_status'] = 'COLLECTED'
        save_state(directory, state)
        return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('submit', 'status', 'collect', 'collect-summary', 'retry-gpu-limit'):
        command = commands.add_parser(name)
        command.add_argument('phase', choices=('pilot', 'main'))
        command.add_argument('--model', choices=MODELS)
        if name == 'submit':
            command.add_argument('--pilot-report', help='Acknowledge manual evaluation of the collected pilot-summary.json and its quota feasibility')
            command.add_argument('--allow-unverified-pilot', action='store_true',
                                 help='Submit main before pilot completes; record that the pilot gate was waived')
    args = parser.parse_args(argv)
    if args.phase == 'main' and not args.model:
        parser.error('main requires --model')
    if args.phase == 'pilot' and args.model:
        parser.error('pilot does not accept --model')
    if args.command == 'collect-summary' and args.phase != 'pilot':
        parser.error('collect-summary is only available for pilot')
    if args.command == 'retry-gpu-limit' and args.phase != 'main':
        parser.error('retry-gpu-limit is only available for main')
    model = args.model or 'all'
    try:
        if args.command == 'submit':
            job = submit(args.phase, model, args.pilot_report, allow_unverified_pilot=args.allow_unverified_pilot)
        elif args.command == 'status':
            job = status(args.phase, model)
        elif args.command == 'collect':
            job = collect(args.phase, model)
        elif args.command == 'retry-gpu-limit':
            job = retry_gpu_limit(model)
        else:
            job = collect_summary()
    except (Busy, ValueError, OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(job, indent=2, sort_keys=True))
    result_status = job.get('summary_status') if args.command == 'collect-summary' else job['status']
    return 1 if result_status in ('SUBMITTING', 'SUBMISSION_UNCONFIRMED', 'PENDING_GPU_SLOT', 'FAILED', 'COLLECTING', 'COLLECTION_FAILED') else 0


if __name__ == '__main__':
    sys.exit(main())
