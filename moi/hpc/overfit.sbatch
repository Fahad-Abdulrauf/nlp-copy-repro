#!/usr/bin/env bash
#SBATCH --job-name=moi-overfit-mamba-s32
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=USR1@180

set -euo pipefail
source "$SLURM_SUBMIT_DIR/moi/hpc/config.sh"
if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing environment overlay: $OVERLAY" >&2
  echo "Set WORK_DIR/OVERLAY before submission." >&2
  exit 2
fi

OUT=${MOMOI_OVERFIT_OUT:-$MOMOI_RESULTS_ROOT/diagnostics/mamba_s32_seed1_fixed_batch}
mkdir -p "$OUT"
echo "job=${SLURM_JOB_ID:-local} host=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1

set +e
moi_in_env python "$MOI_REPO_DIR/moi/fixed_batch_overfit.py" \
  --output_dir "$OUT" --seed 1 --steps "${MOMOI_OVERFIT_STEPS:-500}" \
  --state_dim 32 --layers 24 --hidden_size 1024 --batch_size 64 \
  --context_len 620 --min_train_len 1 --max_train_len 300 \
  --lr 5e-5 --weight_decay 0.1 --warmup_steps 100 --checkpoint_every 50
rc=$?
set -e
if [[ $rc -eq 99 && -n "${SLURM_JOB_ID:-}" ]]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
echo "finished=$(date -Is)"
