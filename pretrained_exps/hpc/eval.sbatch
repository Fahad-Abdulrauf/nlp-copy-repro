#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=08:00:00
# One model x one task x one variant. Arguments are passed straight to run_eval.py, e.g.
#   sbatch --account=... --partition=g2-standard-12 eval.sbatch \
#       --model state-spaces/mamba-370m --task phone_book --variant standard --lengths 20 40 80
# Re-submitting the same command resumes where a killed job stopped.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pretrained_exps/hpc/config.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # everything comes from download.sbatch
nvidia-smi --query-gpu=name,memory.total --format=csv
in_env python pretrained_exps/run_eval.py "$@"
