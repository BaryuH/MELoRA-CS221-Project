"""Quick step-capped Kaggle T4 GLUE benchmark, gated by a short pilot."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/tmp/melora-work')
PROJECT = ROOT / 'project'
OUT = Path('/kaggle/working/glue-benchmark')
COMMIT = '1beecda81a30c8aa8a4ab5e32a58e9e4ff613094'
MODEL_REV = 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'
DATA_REV = 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'
TASKS = ('sst2', 'mrpc', 'stsb', 'cola')
METHODS = ('lora', 'melora')
QUICK_STEPS = {'sst2':1000,'mrpc':100,'stsb':150,'cola':300}


def run_training(python, output, execute):
    """A pilot failure prevents every main run; final splits are never evaluated."""
    def common(task):
        return ['--model-revision', MODEL_REV, '--dataset-revision', DATA_REV,
                '--seed', '42', '--batch-size', '8', '--gradient-accumulation-steps',
                '8' if task == 'cola' else '16', '--max-length', '256', '--precision', 'fp16']
    for method in METHODS:
        args = [python, '-u', '-m', 'src.project_train', '--task', 'sst2', '--method', method,
                '--output-dir', str(output / ('pilot-sst2-' + method)), *common('sst2'),
                '--max-steps', '4']
        execute(args, 'pilot-sst2-' + method)
    completed = 0
    for task in TASKS:
        for method in METHODS:
            name = task + '-' + method
            print(f'Quick run {completed + 1}/8: {name}, cap {QUICK_STEPS[task]} optimizer steps', flush=True)
            args = [python, '-u', '-m', 'src.project_train', '--task', task, '--method', method,
                    '--output-dir', str(output / name), *common(task), '--max-steps', str(QUICK_STEPS[task])]
            execute(args, name)
            completed += 1
            print(f'Main runs completed: {completed}/8 ({completed * 100 / 8:.1f}%)', flush=True)


def stream_command(args, log_path, cwd, env):
    """Mirror subprocess output to the saved log and the Kaggle execution log."""
    with log_path.open('w', encoding='utf-8') as file:
        with subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                file.write(line)
                file.flush()
                print(line, end='', flush=True)
            returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, args)


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    try:
        ROOT.mkdir(exist_ok=False)
        subprocess.run(['git', 'clone', 'https://github.com/BaryuH/MELoRA-CS221-Project.git', str(PROJECT)], check=True)
        subprocess.run(['git', '-C', str(PROJECT), 'checkout', '--detach', COMMIT], check=True)
        actual = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != COMMIT:
            raise RuntimeError('Unexpected project commit')
        archive = ROOT / 'micromamba.tar.bz2'
        subprocess.run(['curl', '-fsSL', 'https://micro.mamba.pm/api/micromamba/linux-64/latest', '-o', str(archive)], check=True)
        subprocess.run(['tar', '-xjf', str(archive), '-C', str(ROOT), 'bin/micromamba'], check=True)
        env = dict(os.environ, MAMBA_ROOT_PREFIX=str(ROOT / 'mamba-root'))
        prefix = ROOT / 'python310'
        python = str(prefix / 'bin/python')
        subprocess.run([str(ROOT / 'bin/micromamba'), 'create', '-y', '-p', str(prefix), '-c', 'conda-forge', 'python=3.10', 'pip'], check=True, env=env)
        subprocess.run([python, '-m', 'pip', 'install', 'torch==2.4.1', '--index-url', 'https://download.pytorch.org/whl/cu124'], check=True, env=env)
        subprocess.run(['bash', str(PROJECT / 'scripts/setup_glue.sh')], check=True, cwd=PROJECT, env=dict(env, PYTHON=python))
        subprocess.run([python, '-c', 'import sys,torch; assert sys.version_info[:2] == (3,10); assert torch.__version__.startswith("2.4.1") and torch.version.cuda == "12.4"; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; assert "T4" in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0), flush=True)'], check=True, env=env)
        with (OUT / 'packages.txt').open('w', encoding='utf-8') as file:
            subprocess.run([python, '-m', 'pip', 'freeze'], check=True, env=env, stdout=file)

        def execute(args, name):
            print('Starting', name, flush=True)
            stream_command(args, OUT / (name + '.log'), PROJECT, env)

        run_training(python, OUT, execute)
        status = {'status': 'complete', 'project_commit': COMMIT, 'total_seconds': time.monotonic() - started,
                  'profile':'quick-step-cap-v1','seed':42,'step_caps':QUICK_STEPS,
                  'effective_batch':32,'max_length':128,'precision':'fp16'}
    except BaseException as exc:
        status = {'status': 'failed', 'project_commit': COMMIT, 'error_type': type(exc).__name__,
                  'message': str(exc), 'total_seconds': time.monotonic() - started}
        (OUT / 'status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
        raise
    (OUT / 'status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
