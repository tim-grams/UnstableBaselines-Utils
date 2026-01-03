HF_REPOSITORY="UnstableBaselines/Qwen3-4B-Base-ConnectFour-v0-train"
RUN_NAME="Test"
ENVIRONMENT="ConnectFour-v0-train"
OPPONENT="google/gemini-2.5-flash-lite"

for tag in $(git ls-remote --tags https://huggingface.co/$HF_REPOSITORY \
  | grep -v '\^{}' \
  | awk -F'/' '{print $NF}' \
  | sort -t'-' -k2,2n); do

  echo ">>> Running eval for checkpoint: $tag"
  python -m unstable.utils.eval --run_name "$RUN_NAME" --model Qwen/Qwen3-4B-Base --adapter_checkpoint "$HF_REPOSITORY" --adapter_revision "$tag" --env "$ENVIRONMENT" > outputs/game_eval/logs/"$RUN_NAME".out 2>&1
done