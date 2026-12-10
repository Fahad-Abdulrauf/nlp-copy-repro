#!/bin/bash
# Submit the evals as one job array, at most MAX_RUNNING tasks on GPUs at once.
#   bash pretrained_exps/hpc/submit_array.sh main hybrid variants
#   MAX_RUNNING=2 bash pretrained_exps/hpc/submit_array.sh main
# Safe to re-submit: finished configs are skipped, half-done ones resume.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"
mkdir -p "$WORK_DIR/logs" "$WORK_DIR/plans"
plan=$WORK_DIR/plans/plan-$(date +%m%d-%H%M%S).txt
in_env python pretrained_exps/hpc/make_plan.py "${@:-main}" > "$plan"
n=$(grep -c . "$plan")
echo "$n array tasks, plan: $plan"
${DRY_RUN:+echo} sbatch --account="$ACCOUNT" --partition="$PART_A100" --gres=gpu:1 \
  --array=0-$((n - 1))%${MAX_RUNNING:-3} --export=ALL,PLAN="$plan" \
  --output="$WORK_DIR/logs/%x-%A_%a.out" pretrained_exps/hpc/eval_array.sbatch
