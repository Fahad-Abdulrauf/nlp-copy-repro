#!/bin/bash
# Submit one job with the right account, partition and log path.
#   bash pretrained_exps/hpc/submit.sh <cpu|l4|a100> <job.sbatch> [args for the job...]
# e.g.
#   bash pretrained_exps/hpc/submit.sh l4 eval.sbatch --model state-spaces/mamba-370m \
#        --task phone_book --variant standard --lengths 20 40 80
set -euo pipefail
source "$(dirname "$0")/config.sh"
kind=${1:?cpu|l4|a100}; job=${2:?job.sbatch}; shift 2
case $kind in
  cpu)  part=$PART_CPU;  gpu=() ;;
  l4)   part=$PART_L4;   gpu=(--gres=gpu:1) ;;
  a100) part=$PART_A100; gpu=(--gres=gpu:1) ;;
  *) echo "first argument must be cpu, l4 or a100"; exit 1 ;;
esac

mkdir -p "$WORK_DIR/logs"
cd "$REPO_DIR"
name=$(basename "$job" .sbatch)
# job name = sbatch name + model short name, so squeue is readable
for ((i=1; i<=$#; i++)); do
  if [ "${!i}" = "--model" ]; then j=$((i+1)); name="$name-${!j##*/}"; fi
  if [ "${!i}" = "--task" ]; then j=$((i+1)); name="$name-${!j}"; fi
  if [ "${!i}" = "--variant" ]; then j=$((i+1)); name="$name-${!j}"; fi
done
${DRY_RUN:+echo} sbatch --account="$ACCOUNT" --partition="$part" "${gpu[@]}" --job-name="$name" \
  --output="$WORK_DIR/logs/%x-%j.out" "pretrained_exps/hpc/$job" "$@"
