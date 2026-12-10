#!/bin/bash
# Cluster paths for the synthetic copy jobs. Uses the same overlay as the
# pretrained evals (conda env `copy`: torch, mamba-ssm, causal-conv1d).
# Slurm account and partitions are the NLP Cloud Bursting allocation, which
# overrides the account in the pretrained config.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$HERE/../../pretrained_exps/hpc/config.sh"

# CSCI-GA 3033 Fall 2026. 300 GPU hours per student. Required on every job.
export ACCOUNT=csci_ga_3033-2026fa
export PART_CPU=n2c48m24              # CPU only
export PART_A100=c12m85-a100-1        # 1 × A100 40GB, 12 cores, 85GB RAM
export PART_A100_2=c24m170-a100-2     # 2 × A100 40GB
export PART_L4=$PART_A100             # no L4 partition on this allocation

export SYN_ROOT=${SYN_ROOT:-$WORK_DIR/synthetic_copy}
export SYN_LOGS=$SYN_ROOT/logs
mkdir -p "$SYN_LOGS" "$SYN_ROOT/runs"
