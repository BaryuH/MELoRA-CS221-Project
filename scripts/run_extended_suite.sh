#!/usr/bin/env bash
# Run the agreed Vietnamese benchmark matrix (2 datasets x 3 backbones x 2 methods) sequentially on one GPU.
# Completed runs with a verified selection.json are skipped automatically; set RESUME_INCOMPLETE=1 to auto-resume interrupted checkpoints.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
phase=${1:-}
case "$phase" in
  pilot) seeds=(42); extra=(--max-steps 100) ;;
  main) seeds=(42 43 44); extra=() ;;
  *) echo 'Usage: bash scripts/run_extended_suite.sh {pilot|main}' >&2; exit 2 ;;
esac
output_root=${OUTPUT_ROOT:-outputs/extended}

model_revision_for() {
  case "$1" in
    phobert-base) echo "01daacda68afe13d83023d16ec647239e344a1e6" ;;
    phobert-base-v2) echo "86cd7fd4c148980922ac11a2cf5e257f2ba639e1" ;;
    xlm-roberta-base) echo "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089" ;;
    *) echo "Unknown model: $1" >&2; return 1 ;;
  esac
}

for dataset in vsfc review; do
  for model in phobert-base phobert-base-v2 xlm-roberta-base; do
    rev=$(model_revision_for "$model")
    for method in lora melora; do
      for seed in "${seeds[@]}"; do
        out_dir="$output_root/$phase/$dataset-$model-$method-s$seed"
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
        bash scripts/run_extended.sh --dataset "$dataset" --model "$model" --method "$method" \
          --seed "$seed" --model-revision "$rev" --precision fp16 \
          --output-dir "$out_dir" "${run_extra[@]}"
      done
    done
  done
done
printf '%s\n' "Completed $phase extended training. Held-out test evaluation remains a separate step."
