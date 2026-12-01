#!/usr/bin/env bash
# Usage: bash scripts/setup_glue.sh
# Run in an activated, isolated Python 3.10 environment. No training is started.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# Copied from ChasonShi/MELoRA at 7915f57c386873938fd72960911c6371497a7709.
# See LICENSE-MELORA.
PYTHON=${PYTHON:-python}
PEFT_SOURCE="$ROOT/src/peft-0.5.0"
[[ -f "$PEFT_SOURCE/setup.py" ]] || { echo 'Missing project PEFT source.' >&2; exit 1; }
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use an isolated Python 3.10 environment"'
# Install PyTorch separately: 2.0.1 for the historical stack, or 2.4.1
# with the cu124 wheel for the CUDA 12.4 local test.
"$PYTHON" -c 'import torch; assert torch.__version__.split("+")[0] in ("2.0.1", "2.4.1"), "Install torch==2.0.1 or torch==2.4.1 first"'
"$PYTHON" -m pip install -r "$ROOT/scripts/requirements-glue.txt"
"$PYTHON" -m pip install --no-deps -e "$PEFT_SOURCE"
"$PYTHON" -m pip check
printf '%s\n' 'Dependencies installed; compatibility, imports, model/data downloads and training remain unverified.'
