#!/bin/bash
#SBATCH --job-name=copy-analyze
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
# Reads every run under $SYN_ROOT/runs and writes figures plus RESULTS.md.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/synthetic_exps/hpc/config.sh"
if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing overlay: $OVERLAY"
  exit 1
fi
in_env python synthetic_exps/analyze.py --runs_dir "$SYN_ROOT/runs" --out_dir "$SYN_ROOT/figures"
echo "figures in $SYN_ROOT/figures"
