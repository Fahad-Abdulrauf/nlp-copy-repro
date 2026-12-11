#!/bin/bash
# Mamba state-size sweep (5 sizes x 3 seeds) plus the LSTM baseline (3 seeds).
# Safe to run again: finished runs, failed runs, and names already in the queue are skipped.
#
#   bash synthetic_exps/hpc/submit_seed1.sh            # seed 1 only (length <= 300)
#   bash synthetic_exps/hpc/submit_seed2.sh            # seed 2 only
#   bash synthetic_exps/hpc/submit_seed3.sh            # seed 3 only
#   bash synthetic_exps/hpc/submit_sweep.sh            # all 3 seeds, length <= 300
#   bash synthetic_exps/hpc/submit_sweep.sh short 1    # seed 1, length <= 30
#   DRY_RUN=1 bash synthetic_exps/hpc/submit_seed1.sh
#
# Settings held fixed across the Mamba state sizes, taken from Appendix A unless noted:
#   Mamba 24 layers, hidden 1024, state size is the only Mamba knob that changes
#   LSTM 4 layers, hidden 1024, dropout 0.65 (hardcoded in the authors' get_model; not in the paper)
#   AdamW lr 5e-5, weight decay 0.1, linear decay, warmup 300, grad clip 1.0 (clip is from the code)
#   batch 64, eval 10 x 64, vocab 26 letters + 4 specials
#   state 128 and 256 use microbatch 32 accumulated twice (same update as batch 64)
#   and eval 20 x 32, because batch 64 does not fit a 40GB A100
#   2000 optimizer steps per epoch (the code default; the paper never defines this)
#   Mamba 15 epochs = 30000 steps, LSTM 300 epochs = 600000 steps
# Each job is 12 hours and resumes from checkpoint.pt. Run this script again to continue.

set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$H/config.sh"
kind=long
seed_only=""
for arg in "$@"; do
  case "$arg" in
    long|short) kind=$arg ;;
    1|2|3) seed_only=$arg ;;
    *)
      echo "arguments: [long|short] [1|2|3]"
      exit 1
      ;;
  esac
done

case "$kind" in
  long)
    TAG=paper_long
    LENGTH=(--min_train_len 1 --max_train_len 300 --context_len 620)
    ;;
  short)
    TAG=paper_short
    LENGTH=(--min_train_len 1 --max_train_len 30 --context_len 420)
    ;;
esac

COMMON=(
  --tag "$TAG"
  --train_task copy
  --eval_task copy
  --vocab_size 26
  --hidden_size 1024
  --lr 5e-5
  --weight_decay 0.1
  --warmup_steps 300
  --grad_clip 1.0
  --steps 2000
  --train_batch_size 64
  --eval_batch_size 64
  --eval_num_batches 10
  --eval_every 200
  --ar_every 2000
  --target_char_acc 0.99
  --dropout 0.65
  "${LENGTH[@]}"
)

launch() {
  local name=$1
  shift
  bash "$H/submit.sh" a100 train.sbatch \
    --output_dir "$SYN_ROOT/runs/$TAG/$name" \
    "${COMMON[@]}" "$@"
}

if [[ -n "$seed_only" ]]; then
  seeds=("$seed_only")
else
  seeds=(1 2 3)
fi

for seed in "${seeds[@]}"; do
  # Seed 1 stays on the NLP account. Seeds 2 and 3 bill ds_ga_1011-2026fa.
  # The GPU partition is the same A100 queue either account uses.
  if [[ "$seed" == "2" || "$seed" == "3" ]]; then
    export SUBMIT_ACCOUNT=ds_ga_1011-2026fa
  else
    unset SUBMIT_ACCOUNT
  fi
  for state in 16 32 64; do
    launch "mamba_s${state}_seed${seed}" \
      --model mamba --state_dim "$state" --seed "$seed" \
      --layers 24 --epochs 15
  done

  # Same Adam update as batch 64: two microbatches of 32, averaged, then one step.
  # Eval sees the same 640 strings (20 x 32). Overrides COMMON because argparse keeps the last flag.
  for state in 128 256; do
    launch "mamba_s${state}_seed${seed}" \
      --model mamba --state_dim "$state" --seed "$seed" \
      --layers 24 --epochs 15 \
      --train_batch_size 32 --grad_accum 2 \
      --eval_batch_size 32 --eval_num_batches 20
  done

  launch "lstm_seed${seed}" \
    --model lstm --seed "$seed" \
    --layers 4 --epochs 300 --state_dim 0
done

echo "queue:"
squeue -u "$USER" -n copy-mamba-s16-seed1,copy-mamba-s32-seed1,copy-lstm-seed1 || true
echo "status:  bash $H/status.sh"
echo "after some evals land:  sbatch --account=$ACCOUNT --partition=$PART_CPU synthetic_exps/hpc/analyze.sbatch"
