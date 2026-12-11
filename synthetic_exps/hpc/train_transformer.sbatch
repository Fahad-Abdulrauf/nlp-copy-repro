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
# One resumable Transformer training run, using the conda env in scratch
# (no mamba-ssm needed for the GPT-NeoX models). Arguments go to
# run_train_transformer.py. Checkpoint is written every --eval_every steps and
# on SIGUSR1; a run whose --output_dir has DONE exits immediately.
#
# Set COPYENV if your env lives elsewhere (default: $SCRATCH/copyenv).
#
#   sbatch synthetic_exps/hpc/train_transformer.sbatch \
#       --model T_rope --seed 1 --lr 5e-5 \
#       --output_dir "$SYN_ROOT/runs/transformer/T_rope_lr5e-5_seed1"
# Prefer submit_transformer.sh, which fills in all paper settings.

set -euo pipefail
COPYENV=${COPYENV:-${SCRATCH:-/scratch/$USER}/copyenv}
PY="$COPYENV/bin/python"
REPO_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}

if [[ ! -x "$PY" ]]; then
  echo "Missing conda env python: $PY"
  echo "Create it with: conda create -p \$SCRATCH/copyenv python=3.10 -y"
  exit 1
fi

echo "job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) date=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1
cd "$REPO_DIR"
"$PY" synthetic_exps/run_train_transformer.py "$@"
echo "trainer finished $(date -Is)"
