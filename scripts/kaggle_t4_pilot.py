"""Kaggle T4 pilot: pinned project, isolated cu124 stack, internal-dev only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
ROOT = Path('/tmp/melora-work')
ROOT.mkdir(exist_ok=False)
PROJECT = ROOT / 'project'
OUT = Path('/kaggle/working/pilot')
OUT.mkdir(exist_ok=False)
COMMIT = 'd7b24dbed1939d4fc3efd2909b7265c30740fe23'
MODEL_REV = 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'
DATA_REV = 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'


def run(args, **kwargs):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(args, check=True, **kwargs)


started = time.monotonic()
try:
    run(['git', 'clone', 'https://github.com/BaryuH/MELoRA-CS221-Project.git', str(PROJECT)])
    run(['git', '-C', str(PROJECT), 'checkout', '--detach', COMMIT])
    actual = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT or subprocess.check_output(['git', '-C', str(PROJECT), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Project checkout does not match the pinned commit')
    run(['curl', '-fsSL', 'https://micro.mamba.pm/api/micromamba/linux-64/latest', '-o', str(ROOT / 'micromamba.tar.bz2')])
    run(['tar', '-xjf', str(ROOT / 'micromamba.tar.bz2'), '-C', str(ROOT), 'bin/micromamba'])
    mamba = str(ROOT / 'bin/micromamba')
    prefix = str(ROOT / 'python310')
    env = dict(os.environ, MAMBA_ROOT_PREFIX=str(ROOT / 'mamba-root'))
    run([mamba, 'create', '-y', '-p', prefix, '-c', 'conda-forge', 'python=3.10', 'pip'], env=env)
    python = str(Path(prefix) / 'bin/python')
    run([python, '-m', 'pip', 'install', 'torch==2.4.1', '--index-url', 'https://download.pytorch.org/whl/cu124'])
    run(['bash', str(PROJECT / 'scripts/setup_glue.sh')], cwd=PROJECT, env=dict(env, PYTHON=python))
    with (OUT / 'packages.txt').open('w', encoding='utf-8') as f:
        subprocess.run([python, '-m', 'pip', 'freeze'], check=True, stdout=f)
    worker = '''import json, os, platform, runpy, sys, time\nfrom pathlib import Path\nimport torch\nout = Path(sys.argv[1]); method = sys.argv[2]\nassert sys.version_info[:2] == (3, 10)\nassert torch.__version__.startswith("2.4.1") and torch.version.cuda == "12.4"\nassert torch.cuda.is_available() and torch.cuda.device_count() == 1\nassert "T4" in torch.cuda.get_device_name(0)\nmeta = {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "project_commit": "%s", "measurement_scope": "whole training process including model loading and internal-dev evaluation"}\n(out / (method + "-environment.json")).write_text(json.dumps(meta, indent=2))\ntorch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.monotonic()\nsys.argv = ["src.project_train", "--task", "sst2", "--method", method, "--output-dir", str(out / method), "--model-revision", "%s", "--dataset-revision", "%s", "--seed", "42", "--max-steps", "4", "--batch-size", "8", "--gradient-accumulation-steps", "4", "--max-length", "128"]\ntry:\n    runpy.run_module("src.project_train", run_name="__main__")\nfinally:\n    torch.cuda.synchronize()\n    (out / (method + "-resources.json")).write_text(json.dumps({"elapsed_seconds": time.monotonic()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30, "scope": meta["measurement_scope"]}, indent=2))\n''' % (COMMIT, MODEL_REV, DATA_REV)
    for method in ('lora', 'melora'):
        print('Starting', method, flush=True)
        with (OUT / (method + '.log')).open('w', encoding='utf-8') as log:
            with subprocess.Popen([python, '-u', '-c', worker, str(OUT), method],
                                  cwd=PROJECT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end='', flush=True)
                returncode = process.wait()
        if returncode:
            raise RuntimeError(method + ' failed; see pilot log')
    (OUT / 'status.json').write_text(json.dumps({'status': 'complete', 'whole_job_seconds': time.monotonic() - started}, indent=2))
except BaseException as exc:
    (OUT / 'status.json').write_text(json.dumps({'status': 'failed', 'error_type': type(exc).__name__, 'message': str(exc), 'whole_job_seconds': time.monotonic() - started}, indent=2))
    raise
