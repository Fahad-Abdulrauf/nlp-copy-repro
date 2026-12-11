#!/bin/bash
# Submit one synthetic job.
#   bash synthetic_exps/hpc/submit.sh <cpu|l4|a100> <job.sbatch> [args...]
#   TIME=24:00:00 bash synthetic_exps/hpc/submit.sh a100 train.sbatch --model lstm ...
# DRY_RUN=1 prints the sbatch line and does not submit.
# A train job whose --output_dir already contains DONE or FAILED is skipped.
# A job name that is already in the queue is skipped, so this script is safe to repeat.
set -euo pipefail
source "$(dirname "$0")/config.sh"
# Every job this script submits bills the DS account. The NLP account in
# config.sh is ignored here. A #SBATCH --account line in the sbatch file
# would otherwise win and send the job to csci_ga_3033-2026fa.
ACCOUNT=ds_ga_1011-2026fa
kind=${1:?cpu|l4|a100}
job=${2:?job.sbatch}
shift 2
case $kind in
  cpu)  part=$PART_CPU;  gpu=() ;;
  l4)   part=$PART_L4;   gpu=(--gres=gpu:1) ;;
  a100) part=$PART_A100; gpu=(--gres=gpu:1) ;;
  *) echo "first argument must be cpu, l4 or a100"; exit 1 ;;
esac

output_dir=""
model=""
seed=""
state=""
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[$i]}" in
    --output_dir) output_dir=${args[$((i+1))]} ;;
    --model) model=${args[$((i+1))]} ;;
    --seed) seed=${args[$((i+1))]} ;;
    --state_dim) state=${args[$((i+1))]} ;;
  esac
done

name=$(basename "$job" .sbatch)
if [[ -n "$output_dir" ]]; then
  # The output_dir basename is unique per run (lr, task, seed all differ),
  # so use it for the job name too. Avoids collisions when model+seed repeat
  # across runs that differ only by lr or task (e.g. the Transformer LR sweep).
  name="copy-$(basename "$output_dir")"
elif [[ -n "$model" ]]; then
  name="copy-${model}"
  [[ "$model" == "mamba" && -n "$state" ]] && name="${name}-s${state}"
  [[ -n "$seed" ]] && name="${name}-seed${seed}"
fi

if [[ -n "$output_dir" && -f "$output_dir/DONE" ]]; then
  echo "skip $name (DONE)"
  exit 0
fi
if [[ -n "$output_dir" && -f "$output_dir/FAILED" ]]; then
  echo "skip $name (FAILED — delete $output_dir/FAILED to retry)"
  exit 0
fi
if squeue -u "$USER" -h -n "$name" | grep -q .; then
  echo "skip $name (already queued)"
  exit 0
fi

mkdir -p "$SYN_LOGS"
cd "$REPO_DIR"
echo "submit $name account=$ACCOUNT partition=$part"
${DRY_RUN:+echo} sbatch --account="$ACCOUNT" --partition="$part" "${gpu[@]}" \
  --job-name="$name" --time="${TIME:-12:00:00}" \
  --output="$SYN_LOGS/%x-%j.out" \
  "synthetic_exps/hpc/$job" "$@"
