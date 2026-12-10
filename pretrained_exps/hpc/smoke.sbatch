#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=00:45:00
# Tiny run of every back-end and task on small models (~10 min on an L4). Results go to
# results/fahad/smoke/ so they don't mix with real runs.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pretrained_exps/hpc/config.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi
SMALL="--exp smoke --eval_batch_size 4 --eval_num_batches 2 --quiet"
in_env python -m pytest -q pretrained_exps/tests
for M in EleutherAI/pythia-160m state-spaces/mamba-130m state-spaces/mamba2-130m; do
  in_env python pretrained_exps/run_eval.py --model $M --task phone_book --lengths 20 --run ${M##*/}__pb $SMALL
  in_env python pretrained_exps/run_eval.py --model $M --task c4_copy --lengths 50 --run ${M##*/}__c4 $SMALL
done
in_env python pretrained_exps/run_eval.py --model state-spaces/mamba-130m --task squad --lengths 40 \
  --squad_num_examples 4 --run mamba-130m__squad --exp smoke --quiet
in_env python pretrained_exps/collect_results.py
echo "SMOKE OK"
