#!/usr/bin/env bash
# Forward the training CLI arguments, including the required model revision.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export HF_HUB_DISABLE_TELEMETRY=1
export MELORA_DATA_CACHE="${MELORA_DATA_CACHE:-$ROOT/outputs/cache/datasets}"
cd "$ROOT"
exec "${PYTHON:-python}" -m extended_benmark.train "$@"
