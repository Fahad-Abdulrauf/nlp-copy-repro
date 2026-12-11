#!/bin/bash
#SBATCH --job-name=copy-pvsuf
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#
# Runs main.py directly (no checkpointing). Use for short jobs only.
# Arguments go to synthetic_exps/main.py.
#
#   sbatch synthetic_exps/hpc/train_legacy.sbatch \
#       --model mamba --train_task prefix_ngram --eval_task prefix_ngram \
#       --n_gram 2 --seed 1 --steps 2000

set -euo pipefail
source "$SLURM_SUBMIT_DIR/synthetic_exps/hpc/config.sh"

if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing overlay: $OVERLAY"
  echo "Build it once with: bash pretrained_exps/hpc/setup_env.sh"
  exit 1
fi

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1
cd "$REPO_DIR/synthetic_exps"
in_env python main.py "$@"
echo "finished $(date -Is)"
