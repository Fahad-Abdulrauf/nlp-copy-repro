# Shared settings for the pretrained-eval jobs on NYU HPC Cloud Bursting.
# Edit here if a path differs on your account; every other script sources this file.

export ACCOUNT=ds_ga_1011-2026fa

# Where big things live (overlay ~15 GB, HF model cache ~50 GB). Not your home quota.
export WORK_DIR=${WORK_DIR:-${SCRATCH:-/scratch/$USER}/nlp-copy}
export OVERLAY=$WORK_DIR/env/copy-evals.ext3
export OVERLAY_TEMPLATE=/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz
export SIF=${SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}
export HF_HOME=$WORK_DIR/hf_cache

# Repo checkout (this file is in <repo>/pretrained_exps/hpc/)
export REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

# Partitions
export PART_CPU=n2c48m24   # 48 cores, ~24 GB RAM: keep --mem under ~20GB
# L4 partitions (g2-standard-*) are not enabled for our account, so "l4" jobs also go to the A100
export PART_L4=c12m85-a100-1
export PART_A100=c12m85-a100-1

# Run a command inside the container with the env active (read-only overlay, GPU visible).
in_env() {
  singularity exec --nv \
    --overlay "$OVERLAY":ro \
    --bind "$WORK_DIR" \
    "$SIF" /bin/bash -c "source /ext3/env.sh; export HF_HOME=$HF_HOME; cd $REPO_DIR; $*"
}
