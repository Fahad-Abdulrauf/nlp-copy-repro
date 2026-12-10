#!/bin/bash
#SBATCH --job-name=copy-smoke
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=00:45:00
#SBATCH --open-mode=append
# Pipeline tests, then a 20-step Mamba. Does not touch the paper sweep directories.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/synthetic_exps/hpc/config.sh"
if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing overlay: $OVERLAY"
  exit 1
fi
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
in_env python -m pytest -q synthetic_exps/tests
OUT="$SYN_ROOT/runs/smoke/mamba_s16_seed1"
in_env python synthetic_exps/run_train.py \
  --model mamba --seed 1 --state_dim 16 --tag smoke \
  --layers 2 --hidden_size 128 --epochs 1 --steps 20 --warmup_steps 2 \
  --train_batch_size 4 --eval_batch_size 4 --eval_num_batches 1 \
  --min_train_len 4 --max_train_len 8 --context_len 40 \
  --eval_every 10 --ar_every 20 --lr 5e-5 --dropout 0 \
  --output_dir "$OUT" --overwrite
echo "SMOKE OK $(date -Is)"
