#!/bin/bash

#SBATCH --job-name=run
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=120:00:00
#SBATCH --partition=gpu-vram-94gb

source /home/tgrams/miniconda3/etc/profile.d/conda.sh
conda activate ub
bash unstable-utils/eval_local_run.sh Connect1.7B Qwen3-1.7B-Base /work/tgrams/ppo/UnstableBaselines/outputs/2025-12-04/19-51-12/WinRateSampling/checkpoints