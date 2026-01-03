#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=TestEval
MODEL_NAME=Qwen/Qwen3-1.7B-Base
ENVIRONMENT="ConnectFour-v0-train"
OPPONENT="google/gemini-2.5-flash-lite"
CHECKPOINTS_DIR="/work/tgrams/ppo/UnstableBaselines/outputs/2025-12-01/02-34-41/Async/checkpoints"

mapfile -t cks < <(find "$BASE" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -V)
python -m unstable.utils.eval --run_name "$RUN_NAME" --model "$MODEL_NAME" --env "$ENVIRONMENT"
for ((i=9; i<${#cks[@]}; i+=10)); do
  ck="${cks[i]}"
  echo "Running checkpoint: $ck"
  python -m unstable.utils.eval --run_name "$RUN_NAME" --model "$MODEL_NAME" --adapter_checkpoint "$CHECKPOINTS_DIR/$ck" --adapter_revision "$ck" --env "$ENVIRONMENT"
done
