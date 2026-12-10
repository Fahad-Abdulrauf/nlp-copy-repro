#!/bin/bash
#SBATCH --job-name=install_flash_attn
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
# Adds flash-attn (only needed for transformerpp-2.7b / mamba2attn-2.7b) to the existing env.
# Installs the prebuilt wheel file directly; pip's own download step fails across filesystems.
# Don't run while other jobs are using the env (it mounts the overlay read-write).
set -eo pipefail
source "$SLURM_SUBMIT_DIR/pretrained_exps/hpc/config.sh"
singularity exec --overlay "$OVERLAY":rw "$SIF" /bin/bash <<'INNER'
set -eo pipefail
source /ext3/env.sh
WHL=flash_attn-2.7.0.post2+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
cd /tmp && wget -q https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.0.post2/$WHL
PIP_CONSTRAINT=/ext3/constraints.txt pip install --no-deps /tmp/$WHL
python -c "import flash_attn, torch; print('flash_attn', flash_attn.__version__, 'torch', torch.__version__)"
echo "FLASH_ATTN OK"
INNER
