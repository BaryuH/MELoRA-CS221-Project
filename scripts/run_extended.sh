#!/usr/bin/env bash
# Forward the training CLI arguments, including the required model revision.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
exec "${PYTHON:-python}" -m extended_benmark.train "$@"
