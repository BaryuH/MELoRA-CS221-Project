#!/usr/bin/env bash
# Forward all arguments to the protocol runner; revisions and output are required.
# Example: bash scripts/run_main.sh --task sst2 --method lora --output-dir outputs/runs/run1 --model-revision SHA --dataset-revision SHA
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export HF_HUB_DISABLE_TELEMETRY=1
export MELORA_DATA_CACHE="${MELORA_DATA_CACHE:-$ROOT/outputs/cache/datasets}"
cd "$ROOT"
exec "${PYTHON:-python}" -m src.project_train "$@"
