"""Standalone Kaggle T4 Vietnamese benchmark payload; JOB_SETTINGS is prepended by the launcher."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

SOURCE_COMMIT = '3ea4934a13bfdb5d9645a8495d0a190224f55ed2'
MODEL_REVISIONS = {
    'phobert-base': '01daacda68afe13d83023d16ec647239e344a1e6',
    'phobert-base-v2': '86cd7fd4c148980922ac11a2cf5e257f2ba639e1',
    'xlm-roberta-base': 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089',
}
DATASETS = ('vsfc', 'review')
METHODS = ('lora', 'melora')
CONFIGS = (('lora', 8, 1), ('melora', 8, 2), ('melora', 8, 4),
           ('melora', 8, 8), ('melora', 4, 2), ('melora', 2, 4), ('melora', 1, 8))
OUT = Path('/kaggle/working/extended-benchmark')


def validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('JOB_SETTINGS must be a dictionary')
    phase, model = settings.get('phase'), settings.get('model')
    if phase not in ('pilot', 'main') or (phase == 'pilot' and model != 'all') or (phase == 'main' and model not in MODEL_REVISIONS):
        raise ValueError('Invalid phase/model combination')
    if settings.get('source_commit') != SOURCE_COMMIT:
        raise ValueError('Unexpected source commit')
    if not isinstance(settings.get('run_id'), str) or not settings['run_id'].strip():
        raise ValueError('Missing run_id')


def stream_command(args, log_path, cwd, env):
    """Stream both subprocess outputs to Kaggle and an exclusive persistent log."""
    with log_path.open('x', encoding='utf-8') as log:
        with subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, args)


def check_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Non-finite value in run artifacts')
    if isinstance(value, dict):
        for item in value.values():
            check_finite(item)
    elif isinstance(value, list):
        for item in value:
            check_finite(item)


def summarize_run(run_dir):
    config = json.loads((run_dir / 'resolved_config.json').read_text(encoding='utf-8'))
    selection = json.loads((run_dir / 'selection.json').read_text(encoding='utf-8'))
    history = [json.loads(line) for line in (run_dir / 'history.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if not history:
        raise ValueError('Empty training history')
    check_finite([config, selection, history])
    runtime = config['runtime']
    for key in ('training_seconds', 'optimization_seconds', 'internal_eval_seconds', 'total_seconds',
                'peak_allocated_bytes', 'peak_reserved_bytes'):
        if not isinstance(runtime.get(key), (int, float)) or isinstance(runtime[key], bool) or runtime[key] < 0:
            raise ValueError(f'Invalid runtime measurement: {key}')
    counts = config['parameter_counts']
    if not isinstance(counts, dict) or not counts:
        raise ValueError('Missing parameter counts')
    return {'dataset': config['dataset'], 'model': config['model'], 'method': config['method'],
            'rank': config['adapter']['rank'], 'blocks': config['adapter']['blocks'],
            'effective_scaling': config['adapter']['effective_scaling'],
            'seed': config['seed'], 'global_step': config['global_step'],
            'actual_epochs': config['actual_epochs'], 'runtime': runtime,
            'parameter_counts': counts, 'selection': selection,
            'train_samples': config['data']['counts']['train'],
            'effective_batch_size': config['effective_batch_size']}


def run_training(python, output, settings, execute, verify):
    """Run only the requested phase, stopping immediately on any failed run or seal."""
    validate_settings(settings)
    phase = settings['phase']
    models = tuple(MODEL_REVISIONS) if phase == 'pilot' else (settings['model'],)
    seeds = (42,)
    summaries = []
    for dataset in DATASETS:
        for model in models:
            for method, rank, blocks in CONFIGS:
                for seed in seeds:
                    name = f'{dataset}-{model}-{method}-r{rank}-n{blocks}-s{seed}'
                    run_dir = output / phase / name
                    if run_dir.exists():
                        raise FileExistsError(f'Refusing to overwrite {run_dir}')
                    args = [python, '-u', '-m', 'extended_benmark.train', '--dataset', dataset,
                            '--model', model, '--method', method, '--seed', str(seed),
                            '--model-revision', MODEL_REVISIONS[model], '--output-dir', str(run_dir),
                            '--rank', str(rank), '--num-blocks', str(blocks),
                            '--epochs', '30', '--batch-size', '8', '--gradient-accumulation-steps', '4',
                            '--max-length', '256', '--precision', 'fp16']
                    if phase == 'pilot':
                        args += ['--max-steps', '8']
                    print(f'{phase} run {len(summaries) + 1}/{len(DATASETS) * len(models) * len(CONFIGS) * len(seeds)}: {name}', flush=True)
                    execute(args, name)
                    verify(run_dir, name)
                    summary = summarize_run(run_dir)
                    summaries.append(summary)
                    print('Run summary: ' + json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    return summaries

def main():
    settings = JOB_SETTINGS
    validate_settings(settings)
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    status = {**settings, 'status': 'running'}

    def save_status():
        status['total_seconds'] = time.monotonic() - started
        (OUT / 'status.json').write_text(json.dumps(status, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    save_status()
    try:
        root = Path(tempfile.mkdtemp(prefix='melora-extended-', dir='/tmp'))
        project = root / 'project'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_DISABLE_TELEMETRY='1',
                   HF_HOME=str(root / 'hf'), HF_DATASETS_CACHE=str(root / 'hf-datasets'),
                   TRANSFORMERS_CACHE=str(root / 'transformers'), MELORA_DATA_CACHE=str(root / 'datasets'),
                   XDG_CACHE_HOME=str(root / 'cache'), PIP_CACHE_DIR=str(root / 'pip-cache'),
                   MAMBA_ROOT_PREFIX=str(root / 'mamba-root'), TMPDIR=str(root / 'tmp'))
        Path(env['TMPDIR']).mkdir()
        def setup(args, name, cwd=None):
            stream_command(args, OUT / (name + '.log'), cwd, env)
        setup(['git', 'clone', 'https://github.com/BaryuH/MELoRA-CS221-Project.git', str(project)], 'clone')
        setup(['git', '-C', str(project), 'checkout', '--detach', SOURCE_COMMIT], 'checkout')
        actual = subprocess.check_output(['git', '-C', str(project), 'rev-parse', 'HEAD'], text=True, env=env).strip()
        if actual != SOURCE_COMMIT:
            raise RuntimeError('Unexpected project commit')
        archive = root / 'micromamba.tar.bz2'
        setup(['curl', '-fsSL', 'https://micro.mamba.pm/api/micromamba/linux-64/latest', '-o', str(archive)], 'download-micromamba')
        setup(['tar', '-xjf', str(archive), '-C', str(root), 'bin/micromamba'], 'extract-micromamba')
        prefix = root / 'python310'
        python = str(prefix / 'bin/python')
        setup([str(root / 'bin/micromamba'), 'create', '-y', '-p', str(prefix), '-c', 'conda-forge', 'python=3.10', 'pip'], 'environment')
        setup([python, '-m', 'pip', 'install', 'torch==2.4.1', '--index-url', 'https://download.pytorch.org/whl/cu124'], 'torch')
        env['PYTHON'] = python
        setup(['bash', str(project / 'scripts/setup_glue.sh')], 'dependencies', project)
        setup([python, '-c', 'import sys,torch,pyvi; assert sys.version_info[:2] == (3,10); assert torch.__version__.split("+")[0] == "2.4.1" and torch.version.cuda == "12.4"; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; assert "T4" in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0), flush=True)'], 'runtime', project)
        setup([python, '-m', 'pip', 'freeze'], 'packages', project)
        def execute(args, name):
            status['current_run'] = name
            save_status()
            stream_command(args, OUT / (name + '.log'), project, env)
        def verify(run_dir, name):
            stream_command([python, '-m', 'src.project_artifacts', '--verify', str(run_dir)], OUT / (name + '-verify.log'), project, env)
        summaries = run_training(python, OUT, settings, execute, verify)
        (OUT / (settings['phase'] + '-summary.json')).write_text(json.dumps(summaries, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        status.update(status='complete', completed_runs=len(summaries), current_run=None)
    except BaseException as exc:
        status.update(status='failed', error_type=type(exc).__name__, message=str(exc))
        save_status()
        raise
    save_status()


if __name__ == '__main__':
    main()
