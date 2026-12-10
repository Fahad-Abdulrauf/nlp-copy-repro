#!/bin/bash
# Cluster paths for the synthetic copy jobs. Uses the same overlay as the
# pretrained evals (conda env `copy`: torch, mamba-ssm, causal-conv1d).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$HERE/../../pretrained_exps/hpc/config.sh"

export SYN_ROOT=${SYN_ROOT:-$WORK_DIR/synthetic_copy}
export SYN_LOGS=$SYN_ROOT/logs
mkdir -p "$SYN_LOGS" "$SYN_ROOT/runs"
