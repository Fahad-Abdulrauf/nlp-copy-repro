#!/usr/bin/env bash
# Submit independent one-A100 runs in priority order. Slurm can run them on
# separate GPUs as resources become available. Default submits S1 seed 1 core.
# Usage: bash moi/hpc/submit_priority.sh [s1-core|s1-sweep|s2|s4|s5|all|more-seeds|all-plus-sweep]
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
source "$H/config.sh"
cd "$MOI_REPO_DIR"
TIER=${1:-s1-core}
read -r -a SEEDS <<< "${MOMOI_SEEDS:-1}"
MOMOI_STEPS_PER_EPOCH=${MOMOI_STEPS_PER_EPOCH:-1000}
MOMOI_MAMBA_EPOCHS=${MOMOI_MAMBA_EPOCHS:-15}
MOMOI_LSTM_EPOCHS=${MOMOI_LSTM_EPOCHS:-300}
MOMOI_CHECKPOINT_EVERY=${MOMOI_CHECKPOINT_EVERY:-200}
export MOMOI_STEPS_PER_EPOCH MOMOI_MAMBA_EPOCHS MOMOI_LSTM_EPOCHS MOMOI_CHECKPOINT_EVERY
echo "steps/epoch=$MOMOI_STEPS_PER_EPOCH (one repository dataset pass defaults to 1000 items; paper does not specify updates/epoch)"
if ! command -v sbatch >/dev/null || ! command -v squeue >/dev/null; then
  echo "Run this on the HPC login node; sbatch and squeue are required." >&2
  exit 2
fi
if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing environment overlay: $OVERLAY" >&2
  echo "Set WORK_DIR/OVERLAY to the installed GPU Python overlay before submitting." >&2
  exit 2
fi

submit_one() {
  local name=$1 out=$2
  shift 2
  if [[ -f "$out/DONE.json" ]]; then
    echo "skip $name (DONE)"
    return
  fi
  if squeue -u "$USER" -h -n "$name" | grep -q .; then
    echo "skip $name (already queued)"
    return
  fi
  local account_args=()
  if [[ -n "${MOMOI_ACCOUNT:-}" ]]; then account_args=(--account="$MOMOI_ACCOUNT"); fi
  echo "queue $name -> $out"
  sbatch --parsable "${account_args[@]}" --partition="$MOMOI_PARTITION" \
    --gres=gpu:1 --cpus-per-task=8 --mem=64GB --time="$MOMOI_TIME" \
    --job-name="$name" --output="$MOMOI_LOG_ROOT/%x-%j.out" \
    "$H/run.sbatch" --output_dir "$out" "$@"
}

copy_s1() {
  local model=$1 seed=$2 state=${3:-32} name out epochs layers micro=64 accum=1
  if [[ "$model" == mamba ]]; then epochs=$MOMOI_MAMBA_EPOCHS; layers=24; else epochs=$MOMOI_LSTM_EPOCHS; layers=4; state=0; fi
  if [[ "$model" == mamba && ( "$state" == 128 || "$state" == 256 ) ]]; then micro=32; accum=2; fi
  name="moi-s1-${model}-s${state}-seed${seed}"
  [[ "$model" == lstm ]] && name="moi-s1-lstm-seed${seed}"
  out="$MOMOI_RESULTS_ROOT/s1/${model}_s${state}_seed${seed}"
  submit_one "$name" "$out" --task copy --model "$model" --seed "$seed" \
    --state_dim "$state" --layers "$layers" --hidden_size 1024 --dropout 0.65 \
    --max_train_len 300 --min_train_len 1 --context_len 620 \
    --epochs "$epochs" --steps_per_epoch "$MOMOI_STEPS_PER_EPOCH" --batch_size "$micro" --grad_accum "$accum" \
    --checkpoint_every "$MOMOI_CHECKPOINT_EVERY" --eval_lengths 300 --eval_examples 640
}

length_generalization() {
  local model=$1 seed=$2 epochs=$MOMOI_LSTM_EPOCHS layers=4 state=0
  if [[ "$model" == mamba ]]; then epochs=$MOMOI_MAMBA_EPOCHS; layers=24; state=32; fi
  local name="moi-s2-${model}-seed${seed}"
  local out="$MOMOI_RESULTS_ROOT/s2/${model}_seed${seed}"
  submit_one "$name" "$out" --task copy --model "$model" --seed "$seed" \
    --state_dim "$state" --layers "$layers" --hidden_size 1024 --dropout 0.65 \
    --max_train_len 50 --min_train_len 5 --context_len 420 \
    --epochs "$epochs" --stop_on_perfect --steps_per_epoch "$MOMOI_STEPS_PER_EPOCH" --batch_size 64 \
    --checkpoint_every "$MOMOI_CHECKPOINT_EVERY" --eval_lengths 37,50,100,200,500,1000 --eval_examples 640
}

lookup() {
  local task=$1 model=$2 seed=$3 epochs=$MOMOI_LSTM_EPOCHS layers=4 state=0
  if [[ "$model" == mamba ]]; then epochs=$MOMOI_MAMBA_EPOCHS; layers=24; state=32; fi
  local name="moi-${task}-${model}-seed${seed}"
  local out="$MOMOI_RESULTS_ROOT/${task}/${model}_seed${seed}"
  submit_one "$name" "$out" --task "$task" --model "$model" --seed "$seed" \
    --state_dim "$state" --layers "$layers" --hidden_size 1024 --dropout 0.65 \
    --max_train_len 30 --min_train_len 5 --context_len 420 \
    --n_gram "${MOMOI_NGRAM:-3}" --length_answer "${MOMOI_LOOKUP_K:-0}" \
    --epochs "$epochs" --steps_per_epoch "$MOMOI_STEPS_PER_EPOCH" --batch_size 64 \
    --checkpoint_every "$MOMOI_CHECKPOINT_EVERY" --eval_lengths 10,30,50,70,100 --eval_examples 640
}

case "$TIER" in
  s1-core)
    # Main S1 result first: best-reported Mamba state S=32 and the LSTM baseline.
    for seed in "${SEEDS[@]}"; do copy_s1 mamba "$seed" 32; done
    for seed in "${SEEDS[@]}"; do copy_s1 lstm "$seed"; done
    ;;
  s1-sweep)
    for seed in "${SEEDS[@]}"; do
      for state in 16 32 64 128 256; do copy_s1 mamba "$seed" "$state"; done
    done
    ;;
  s2)
    for seed in "${SEEDS[@]}"; do length_generalization mamba "$seed"; done
    for seed in "${SEEDS[@]}"; do length_generalization lstm "$seed"; done
    ;;
  s4|s5)
    task=suffix_ngram; [[ "$TIER" == s5 ]] && task=prefix_ngram
    for model in mamba lstm; do for seed in "${SEEDS[@]}"; do lookup "$task" "$model" "$seed"; done; done
    ;;
  all)
    bash "$H/submit_priority.sh" s1-core
    bash "$H/submit_priority.sh" s2
    bash "$H/submit_priority.sh" s4
    bash "$H/submit_priority.sh" s5
    ;;
  more-seeds)
    MOMOI_SEEDS="2 3" bash "$H/submit_priority.sh" s1-core
    MOMOI_SEEDS="2 3" bash "$H/submit_priority.sh" s2
    MOMOI_SEEDS="2 3" bash "$H/submit_priority.sh" s4
    MOMOI_SEEDS="2 3" bash "$H/submit_priority.sh" s5
    ;;
  all-plus-sweep)
    bash "$H/submit_priority.sh" all
    bash "$H/submit_priority.sh" s1-sweep
    ;;
  *) echo "usage: $0 [s1-core|s1-sweep|s2|s4|s5|all|more-seeds|all-plus-sweep]" >&2; exit 2 ;;
esac
