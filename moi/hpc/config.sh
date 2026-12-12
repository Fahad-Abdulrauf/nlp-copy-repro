#!/usr/bin/env bash
set -euo pipefail

MOI_HPC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MOI_REPO_DIR=$(cd "$MOI_HPC_DIR/../.." && pwd)

# Reuse the repository's NYU container/overlay launcher. Override WORK_DIR or
# OVERLAY in the shell before submission if the environment lives elsewhere.
source "$MOI_REPO_DIR/pretrained_exps/hpc/config.sh"

# Keep new moi runs beside the original synthetic-copy runs, under WORK_DIR.
MOMOI_RESULTS_ROOT=${MOMOI_RESULTS_ROOT:-$WORK_DIR/synthetic_copy/moi/results}
MOMOI_LOG_ROOT=${MOMOI_LOG_ROOT:-$MOMOI_RESULTS_ROOT/logs}
MOMOI_PARTITION=${MOMOI_PARTITION:-c12m85-a100-1}
MOMOI_TIME=${MOMOI_TIME:-12:00:00}
mkdir -p "$MOMOI_RESULTS_ROOT" "$MOMOI_LOG_ROOT"

# Mount both the checkout and result area inside the container. The shared
# pretrained helper only binds WORK_DIR, which may not contain this checkout.
moi_in_env() {
  singularity exec --nv --overlay "$OVERLAY":ro \
    --bind "$WORK_DIR" --bind "$MOI_REPO_DIR" --bind "$MOMOI_RESULTS_ROOT" \
    "$SIF" /bin/bash -c "source /ext3/env.sh; cd '$MOI_REPO_DIR'; $*"
}
