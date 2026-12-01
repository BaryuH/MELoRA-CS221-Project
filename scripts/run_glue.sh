#!/usr/bin/env bash
# Usage: bash scripts/run_glue.sh TASK METHOD SEED MAX_STEPS RUN_ID
# TASK: sst2|mrpc|stsb|cola; METHOD: lora|melora. One new run only.
# MAX_STEPS must be positive: choose an explicit bounded budget, not a sweep.
# Optional: OUTPUT_ROOT, PYTHON, MODEL_REVISION, CUDA_VISIBLE_DEVICES.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash scripts/run_glue.sh {sst2|mrpc|stsb|cola} {lora|melora} SEED MAX_STEPS RUN_ID" >&2
  exit 2
fi
task=$1 method=$2 seed=$3 steps=$4 run_id=$5
case "$task" in
  sst2) lr=5e-4 ;;
  mrpc|stsb|cola) lr=4e-4 ;;
  *) echo "Unsupported task: $task" >&2; exit 2 ;;
esac
case "$method" in
  lora) mode=base; blocks=1 ;;
  melora) mode=me; blocks=2 ;;
  *) echo "Unsupported method: $method" >&2; exit 2 ;;
esac
if ! [[ "$seed" =~ ^[0-9]+$ && "$steps" =~ ^[1-9][0-9]*$ && "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo 'Invalid seed, positive max steps, or run ID.' >&2
  exit 2
fi
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SOURCE_REVISION=7915f57c386873938fd72960911c6371497a7709
PYTHON=${PYTHON:-python}
"$PYTHON" - "$ROOT/src/peft-0.5.0/src" <<'PY'
import pathlib, sys
import peft
from peft import MELoraConfig
source = pathlib.Path(sys.argv[1]).resolve()
if not pathlib.Path(peft.__file__).resolve().is_relative_to(source):
    raise SystemExit(f"Wrong PEFT import: {peft.__file__}; expected under {source}")
PY
output_root=${OUTPUT_ROOT:-"$ROOT/outputs/runs"}
mkdir -p "$output_root"
run_dir="$output_root/$run_id"
if ! mkdir "$run_dir"; then
  echo "Run directory already exists; refusing to overwrite or resume: $run_dir" >&2
  exit 1
fi
run_dir=$(cd "$run_dir" && pwd)
export WANDB_DISABLED=true
export HF_HUB_DISABLE_TELEMETRY=1
{
  echo "MELoRA source origin $SOURCE_REVISION (project copy may differ); task=$task method=$method seed=$seed max_steps=$steps"
  echo 'WARNING: Training smoke only, not a valid main result: upstream trains on official train; this launcher disables evaluation to avoid exposing official validation.'
  echo 'WARNING: The custom AdamW ignores CLI weight_decay; split manifests, pinned dataset revision, detailed optimizer/VRAM logging and protocol metrics are not implemented.'
  echo 'WARNING: Model revision defaults to main unless MODEL_REVISION is set; stack and launcher are not yet validated.'
  "$PYTHON" --version
  "$PYTHON" -m pip freeze
  printf 'Command:'
  cmd=("$PYTHON" "$ROOT/src/run_glue_lora.py"
    --model_name_or_path FacebookAI/roberta-base --model_revision "${MODEL_REVISION:-main}"
    --task_name "$task" --do_train --max_seq_length 128
    --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 4
    --max_steps "$steps" --learning_rate "$lr" --warmup_ratio 0.06
    --save_strategy no --logging_steps 10 --seed "$seed"
    --lora_alpha 16 --lora_dropout 0.05 --lora_bias none --lora_task_type SEQ_CLS
    --target_modules query value --rank 8 --l_num "$blocks" --mode "$mode"
    --report_to none --output_dir "$run_dir/model" --logging_dir "$run_dir/log" --run_name "$run_id")
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
} 2>&1 | tee "$run_dir/console.log"
