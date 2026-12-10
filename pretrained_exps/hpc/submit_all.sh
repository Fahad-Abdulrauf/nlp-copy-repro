#!/bin/bash
# Older one-job-per-config submitter. Prefer submit_array.sh (capped job array, fewer node boots).
# Submit the full grid of pretrained evals. Pick a group so you can launch in waves:
#   bash pretrained_exps/hpc/submit_all.sh main      # standard prompts, every model, phone_book + c4 (standard, random) + squad
#   bash pretrained_exps/hpc/submit_all.sh variants  # extension D on the ~1.4B trio
#   bash pretrained_exps/hpc/submit_all.sh hybrid    # Transformer++ and Mamba-2 hybrid 2.7B (needs flash-attn)
# Add DRY_RUN=1 in front to print the sbatch commands without submitting.
# Every job resumes if re-submitted, so a wave can be re-run after preemptions.
set -euo pipefail
H=$(dirname "$0")
group=${1:-main}

# Length grids. Phone book: entries (~11 tokens each, so >~180 entries exceeds the 2048-token
# training context; run_eval.py flags those rows with over_context). C4: tokens to copy.
PB_LENGTHS="20 40 60 80 100 120 140 160 200"
C4_LENGTHS="25 50 100 200 300 400 500 600 800"

SMALL_MODELS="EleutherAI/pythia-410m EleutherAI/pythia-1.4b state-spaces/mamba-370m state-spaces/mamba-1.4b state-spaces/mamba2-370m state-spaces/mamba2-780m state-spaces/mamba2-1.3b state-spaces/mamba2-130m"
BIG_MODELS="EleutherAI/pythia-2.8b state-spaces/mamba-2.8b state-spaces/mamba2-2.7b"
TRIO="EleutherAI/pythia-1.4b state-spaces/mamba-1.4b state-spaces/mamba2-1.3b"

gpu_for() { case $1 in *2.8b|*2.7b) echo a100 ;; *) echo l4 ;; esac; }

run() {  # model task variant [lengths...]
  local m=$1 t=$2 v=$3; shift 3
  local L=(); [ $# -gt 0 ] && L=(--lengths "$@")
  bash "$H/submit.sh" "$(gpu_for "$m")" eval.sbatch --model "$m" --task "$t" --variant "$v" "${L[@]}" --quiet
}

case $group in
  main)
    for m in $SMALL_MODELS $BIG_MODELS; do
      run "$m" phone_book standard $PB_LENGTHS
      run "$m" c4_copy standard $C4_LENGTHS
      run "$m" c4_copy random $C4_LENGTHS
      run "$m" squad standard
    done ;;
  variants)
    for m in $TRIO; do
      for v in one_shot zero_shot sep_dash sep_is dashed_number instruction query_first; do
        run "$m" phone_book "$v" $PB_LENGTHS
      done
      run "$m" c4_copy shuffled_words $C4_LENGTHS
    done ;;
  hybrid)
    for m in state-spaces/transformerpp-2.7b state-spaces/mamba2attn-2.7b; do
      run "$m" phone_book standard $PB_LENGTHS
      run "$m" c4_copy standard $C4_LENGTHS
      run "$m" c4_copy random $C4_LENGTHS
      run "$m" squad standard
    done ;;
  *) echo "group must be main, variants or hybrid"; exit 1 ;;
esac
