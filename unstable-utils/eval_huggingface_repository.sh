HF_REPOSITORY="tim-grams/Qwen3-4B-Base-Battleship"

mkdir -p eval_results/logs
for tag in $(git ls-remote --tags https://huggingface.co/$HF_REPOSITORY \
  | grep -v '\^{}' \
  | awk -F'/' '{print $NF}' \
  | sort -t'-' -k2,2n); do

  echo ">>> Running eval for checkpoint: $tag"
  python -m unstable.utils.eval --config eval --base Qwen/Qwen3-4B-Base --hf "$HF_REPOSITORY" --checkpoint "$tag" > eval_results/logs/"$tag".out 2>&1
done