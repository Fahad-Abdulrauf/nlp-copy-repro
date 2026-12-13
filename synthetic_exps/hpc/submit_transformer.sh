#!/bin/bash
# Nathan's jobs: Transformer LR sweep + 3-seed baseline + prefix-vs-suffix control.
# Safe to run again: finished runs and jobs already in the queue are skipped.
#
# Usage:
#   bash synthetic_exps/hpc/submit_transformer.sh           # all jobs
#   bash synthetic_exps/hpc/submit_transformer.sh lrsweep   # LR sweep only (seed 1)
#   bash synthetic_exps/hpc/submit_transformer.sh seeds     # 3-seed baseline only
#   bash synthetic_exps/hpc/submit_transformer.sh pvsuf     # prefix-vs-suffix only
#   DRY_RUN=1 bash synthetic_exps/hpc/submit_transformer.sh # print commands, don't submit
#
# Settings held fixed (paper Appendix A unless noted):
#   T_rope 12 layers, hidden 1024, 16 heads
#   AdamW weight_decay 0.1, warmup 100, grad_clip 1.0
#   batch 64, eval 10 x 64, vocab 26 letters + 4 specials
#   train lengths 1–300, context 620 (same as Mamba sweep)
#   15 epochs = 30000 steps (same as Mamba)
#   n_gram 2 for prefix/suffix tasks (small enough to find unique n-grams reliably)
#
# Baseline lr for 3-seed runs: 5e-5 (the paper's fixed value for Transformers).
# If the LR sweep shows a better lr, re-run with:
#   BEST_LR=<value> bash synthetic_exps/hpc/submit_transformer.sh seeds

set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$H/config.sh"

# Which subset to run (default: all)
MODE=${1:-all}

# FAST=1 shrinks each run to 2 epochs (4000 steps, ~10-15 min) for same-day
# curves. Leave unset for the paper-matching 15 epochs (30000 steps, ~1-2 hr).
EPOCHS=${EPOCHS:-$([[ "${FAST:-0}" == "1" ]] && echo 2 || echo 15)}

COMMON=(
  --model T_rope
  --hidden_size 1024
  --layers 12
  --heads 16
  --vocab_size 26
  --weight_decay 0.1
  --warmup_steps 100
  --grad_clip 1.0
  --steps 2000
  --epochs "$EPOCHS"
  --train_batch_size 64
  --eval_batch_size 64
  --eval_num_batches 10
  --eval_every 200
  --min_train_len 1
  --max_train_len 300
  --context_len 620
  --target_char_acc 0.99
  --train_task copy
  --eval_task copy
)

BEST_LR=${BEST_LR:-5e-5}

launch() {
  local name=$1
  shift
  bash "$H/submit.sh" a100 train_transformer.sbatch \
    --output_dir "$SYN_ROOT/runs/transformer/$name" \
    "${COMMON[@]}" "$@"
}

# ── LR sweep: 5 learning rates, seed 1, copy task ───────────────────────────
# Goal: reproduce whether the paper's fixed lr=5e-5 for Transformers is optimal,
# matching the sweep given to Mamba (Appendix B). Best lr picked by best_char.
run_lrsweep() {
  echo "=== LR sweep ==="
  export SUBMIT_ACCOUNT=ds_ga_1011-2026fa
  for lr in 1e-5 5e-5 1e-4 5e-4 1e-3; do
    local tag="lr_sweep/T_rope_lr${lr}_seed1"
    launch "$tag" --lr "$lr" --seed 1 \
      --tag lr_sweep
  done
}

# ── 3-seed baseline: best lr (default 5e-5), copy task ──────────────────────
# Goal: measure variance of the Transformer's copy performance across seeds,
# matching Mohamed's 3-seed Mamba/LSTM runs for a fair comparison.
run_seeds() {
  echo "=== 3-seed baseline (lr=$BEST_LR) ==="
  export SUBMIT_ACCOUNT=ds_ga_1011-2026fa
  for seed in 1 2 3; do
    local tag="baseline/T_rope_lr${BEST_LR}_seed${seed}"
    launch "$tag" --lr "$BEST_LR" --seed "$seed" \
      --tag baseline
  done
}

# ── Prefix-vs-suffix control ─────────────────────────────────────────────────
# Goal: test whether Mamba's failure is specific to suffix lookup (which requires
# memory of a prefix key) vs prefix lookup (which does not). T_rope runs here are
# the control — if Transformer succeeds at both and Mamba fails only at suffix,
# that supports the memory hypothesis.
# We also run Mamba for comparison (1 seed each; Mohamed's seeds cover copy).
run_pvsuf() {
  echo "=== Prefix-vs-suffix control ==="
  export SUBMIT_ACCOUNT=ds_ga_1011-2026fa

  NGRAM_ARGS=(--n_gram 2 --length_answer 0)

  for task in prefix_ngram suffix_ngram; do
    # Transformer
    local tag="pvsuf/T_rope_${task}_lr${BEST_LR}_seed1"
    bash "$H/submit.sh" a100 train_transformer.sbatch \
      --output_dir "$SYN_ROOT/runs/transformer/$tag" \
      --model T_rope \
      --hidden_size 1024 --layers 12 --heads 16 \
      --vocab_size 26 \
      --weight_decay 0.1 --warmup_steps 100 --grad_clip 1.0 \
      --steps 2000 --epochs "$EPOCHS" \
      --train_batch_size 64 --eval_batch_size 64 --eval_num_batches 10 \
      --eval_every 200 \
      --min_train_len 10 --max_train_len 300 --context_len 620 \
      --target_char_acc 0.99 \
      --train_task "$task" --eval_task "$task" \
      --lr "$BEST_LR" --seed 1 \
      --tag pvsuf \
      "${NGRAM_ARGS[@]}"

    # Mamba seed 1 for direct comparison. Needs mamba-ssm, which the conda env
    # does NOT have — so it runs via the Singularity overlay (train_legacy.sbatch
    # uses `in_env`). Gated behind WITH_MAMBA=1 so the Transformer-only conda runs
    # above never fail. Enable once the overlay exists (pretrained_exps/hpc/setup_env.sh)
    # or coordinate with Mohamed, who trains Mamba anyway.
    # run_train.py is not used here because it only supports --train_task copy.
    if [[ "${WITH_MAMBA:-0}" == "1" ]]; then
      bash "$H/submit.sh" a100 train_legacy.sbatch \
        --model mamba --state_dim 32 --seed 1 \
        --layers 24 --hidden_size 1024 \
        --vocab_size 26 \
        --lr 5e-5 \
        --steps 2000 \
        --train_batch_size 64 --eval_batch_size 64 --eval_num_batches 10 \
        --min_train_len 10 --max_train_len 300 --context_len 620 \
        --train_task "$task" --eval_task "$task" \
        --n_gram 2
    else
      echo "  (skipping Mamba $task — set WITH_MAMBA=1 once the overlay is built)"
    fi
  done
}

case "$MODE" in
  lrsweep) run_lrsweep ;;
  seeds)   run_seeds ;;
  pvsuf)   run_pvsuf ;;
  all)
    run_lrsweep
    run_seeds
    run_pvsuf
    ;;
  *)
    echo "unknown mode: $MODE (use lrsweep | seeds | pvsuf | all)"
    exit 1
    ;;
esac

echo ""
echo "queue:"
squeue -u "$USER" --format="%.18i %.9P %.30j %.8T %.10M %.6D %R" || true
echo ""
echo "watch results:  bash $H/status.sh"
echo "re-run this script at any time to submit missing/incomplete jobs"
