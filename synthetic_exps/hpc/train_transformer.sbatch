#!/bin/bash
#SBATCH --job-name=copy-transformer
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:SIGUSR1@180
#
# One resumable Transformer training run. Arguments go to run_train_transformer.py.
# Checkpoint is written every --eval_every steps and on SIGUSR1.
# A run whose --output_dir already has DONE exits immediately (safe to resubmit).
#
#   sbatch synthetic_exps/hpc/train_transformer.sbatch \
#       --model T_rope --seed 1 --lr 5e-5 \
#       --output_dir "$SYN_ROOT/runs/transformer/T_rope_lr5e-5_seed1"
# Prefer submit_transformer.sh, which fills in all paper settings.

set -euo pipefail
source "$SLURM_SUBMIT_DIR/synthetic_exps/hpc/config.sh"

if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing overlay: $OVERLAY"
  echo "Build it once with: bash pretrained_exps/hpc/setup_env.sh"
  exit 1
fi

echo "job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) date=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1
in_env python synthetic_exps/run_train_transformer.py "$@"
echo "trainer finished $(date -Is)"
