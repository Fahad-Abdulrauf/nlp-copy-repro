#!/usr/bin/env bash
# One-GPU transformer run using the same NYU overlay and output paths as moi runs.
# Submit from the repository root; arguments go to synthetic_exps/run_train_transformer.py.
# The trainer checkpoints every --eval_every steps and on the Slurm warning signal.

set -euo pipefail
source "$SLURM_SUBMIT_DIR/moi/hpc/config.sh"

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1
moi_in_env python synthetic_exps/run_train_transformer.py "$@"
echo "finished=$(date -Is)"
