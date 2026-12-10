#!/bin/bash
# Step 1 of the env setup. Run on the login node:  bash pretrained_exps/hpc/setup_env.sh
# Copies an empty overlay into $WORK_DIR and submits install_env.sbatch (CPU node) to fill it.
set -euo pipefail
source "$(dirname "$0")/config.sh"

for f in "$SIF" "$OVERLAY_TEMPLATE"; do
  [ -e "$f" ] || { echo "MISSING: $f  -> run 'ls /share/apps/images /share/apps/overlay-fs-ext3' and fix config.sh"; exit 1; }
done
mkdir -p "$WORK_DIR/env" "$HF_HOME" "$WORK_DIR/logs"
if [ -e "$OVERLAY" ]; then
  echo "Overlay already exists: $OVERLAY (delete it to start over)"
else
  echo "Copying overlay template..."
  cp "$OVERLAY_TEMPLATE" "$OVERLAY.gz" && gunzip "$OVERLAY.gz"
fi
cd "$REPO_DIR"
sbatch --account="$ACCOUNT" --partition="$PART_CPU" \
  --output="$WORK_DIR/logs/%x-%j.out" pretrained_exps/hpc/install_env.sbatch
echo "Submitted. Watch with: squeue -u \$USER   and   tail -f $WORK_DIR/logs/install_env-*.out"
