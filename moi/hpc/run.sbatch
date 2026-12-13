#!/usr/bin/env bash
#SBATCH --job-name=moi-synthetic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=USR1@180

set -euo pipefail
source "$SLURM_SUBMIT_DIR/moi/hpc/config.sh"
if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing environment overlay: $OVERLAY" >&2
  echo "Set WORK_DIR/OVERLAY or prepare the repo HPC overlay first." >&2
  exit 2
fi

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1
set +e
moi_in_env python "$MOI_REPO_DIR/moi/run_experiments.py" "$@"
rc=$?
set -e
if [[ $rc -eq 99 && -n "${SLURM_JOB_ID:-}" ]]; then
  if [[ "${MOMOI_REQUEUE_ON_TIMEOUT:-1}" == "1" ]]; then
    echo "checkpointed; asking Slurm to requeue job ${SLURM_JOB_ID}"
    scontrol requeue "$SLURM_JOB_ID"
  else
    echo "checkpointed; timeout requeue disabled"
  fi
  exit 0
fi
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
echo "finished=$(date -Is)"
