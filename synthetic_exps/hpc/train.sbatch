#!/bin/bash
#SBATCH --job-name=copy-train
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:SIGUSR1@180
#
# One resumable copy-training run. Arguments go to synthetic_exps/run_train.py.
# Re-submit the same command after a timeout. --requeue covers preemption.
# The trainer writes checkpoint.pt every eval (default every 200 steps) and on SIGUSR1.
# A run that already has DONE in its --output_dir exits immediately.
#
#   sbatch synthetic_exps/hpc/train.sbatch --model mamba --state_dim 32 --seed 1 \
#       --output_dir "$SYN_ROOT/runs/paper_long/mamba_s32_seed1"
# Prefer synthetic_exps/hpc/submit_sweep.sh, which fills in the paper settings.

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
in_env python synthetic_exps/run_train.py "$@"
echo "trainer finished $(date -Is)"
