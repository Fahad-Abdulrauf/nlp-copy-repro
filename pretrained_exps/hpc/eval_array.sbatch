#!/bin/bash
#SBATCH --job-name=evalarr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=10:00:00
# One array task = one line of the plan file (one model, several configs, model loaded once).
# Submitted by submit_array.sh with a concurrency cap.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pretrained_exps/hpc/config.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
in_env python pretrained_exps/run_many.py --plan "$PLAN" --line "$SLURM_ARRAY_TASK_ID"
