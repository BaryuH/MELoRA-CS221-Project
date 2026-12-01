#!/usr/bin/env bash
# Run the agreed GLUE matrix sequentially on one GPU; inspect pilot before main.
# Completed runs with a verified selection.json are skipped automatically; set RESUME_INCOMPLETE=1 to auto-resume interrupted checkpoints.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
phase=${1:-}
case "$phase" in
  pilot) seeds=(42); extra=(--max-steps 100) ;;
  quick) seeds=(42); extra=() ;;
  main) seeds=(42 43 44); extra=() ;;
  *) echo 'Usage: bash scripts/run_glue_suite.sh {pilot|quick|main}' >&2; exit 2 ;;
esac
declare -A quick_steps=([sst2]=1000 [mrpc]=100 [stsb]=150 [cola]=300)
output_root=${OUTPUT_ROOT:-outputs/glue}
for task in sst2 mrpc stsb cola; do
  if [[ "$phase" == quick ]]; then extra=(--max-steps "${quick_steps[$task]}"); fi
  for method in lora melora; do
    for seed in "${seeds[@]}"; do
      out_dir="$output_root/$phase/$task-$method-s$seed"
      if [[ -f "$out_dir/selection.json" ]]; then
        if "${PYTHON:-python}" -m src.project_artifacts --verify "$out_dir" >/dev/null 2>&1; then
          printf 'Skipping verified completed run: %s\n' "$out_dir"
          continue
        fi
        echo "Refusing to continue: $out_dir has an invalid or unverified selection.json" >&2
        exit 1
      fi
      run_extra=("${extra[@]}")
      if [[ "${RESUME_INCOMPLETE:-0}" == "1" && -d "$out_dir/checkpoints" ]]; then
        run_extra+=(--resume-from-checkpoint auto)
      fi
      bash scripts/run_main.sh --task "$task" --method "$method" --seed "$seed" \
        --model-revision e2da8e2f811d1448a5b465c236feacd80ffbac7b \
        --dataset-revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c \
        --precision fp16 --output-dir "$out_dir" "${run_extra[@]}"
    done
  done
done
printf '%s\n' "Completed $phase training. Final evaluation remains a separate step."
if [[ "$phase" == quick ]]; then
  printf '%s\n' 'Quick profile: one seed, capped optimizer steps. Do not report full-paper epochs or seed mean/SD.'
fi
