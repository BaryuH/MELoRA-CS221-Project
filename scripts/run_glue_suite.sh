#!/usr/bin/env bash
# Run the agreed matrix sequentially on one GPU; inspect pilot before main.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
phase=${1:-}
case "$phase" in
  pilot) seeds=(42); extra=(--max-steps 100) ;;
  main) seeds=(42 43 44); extra=() ;;
  *) echo 'Usage: bash scripts/run_glue_suite.sh {pilot|main}' >&2; exit 2 ;;
esac
output_root=${OUTPUT_ROOT:-outputs/glue}
for task in sst2 mrpc stsb cola; do
  for method in lora melora; do
    for seed in "${seeds[@]}"; do
      bash scripts/run_main.sh --task "$task" --method "$method" --seed "$seed" \
        --model-revision e2da8e2f811d1448a5b465c236feacd80ffbac7b \
        --dataset-revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c \
        --precision fp16 --output-dir "$output_root/$phase/$task-$method-s$seed" "${extra[@]}"
    done
  done
done
printf '%s\n' "Completed $phase training. Final evaluation remains a separate step."
