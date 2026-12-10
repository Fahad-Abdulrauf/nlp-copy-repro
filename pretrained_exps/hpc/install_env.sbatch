#!/bin/bash
#SBATCH --job-name=install_env
#SBATCH --cpus-per-task=12
#SBATCH --mem=16GB
#SBATCH --time=04:00:00
# Fills the overlay with Miniforge + torch + mamba-ssm (+ flash-attn for Transformer++/hybrid).
# Submitted by setup_env.sh; no GPU needed (pip uses prebuilt wheels, else compiles with nvcc).
set -eo pipefail
source "$SLURM_SUBMIT_DIR/pretrained_exps/hpc/config.sh"

singularity exec --overlay "$OVERLAY":rw "$SIF" /bin/bash <<'INNER'
set -eo pipefail
if [ ! -x /ext3/miniforge3/bin/python ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p /ext3/miniforge3
fi
cat > /ext3/env.sh <<'ENV'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate copy
ENV
source /ext3/miniforge3/etc/profile.d/conda.sh
conda env list | grep -q '^copy ' || conda create -y -n copy python=3.11
conda activate copy

# Versions chosen to fit together: mamba-ssm 2.2.4 imports generation classes that newer
# transformers removed, so transformers stays on 4.46.
# torch must match the container's CUDA 12.1; the constraint stops later installs from upgrading it
echo "torch==2.5.1" > /ext3/constraints.txt
export PIP_CONSTRAINT=/ext3/constraints.txt
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.46.3" "datasets>=2.14,<4" "accelerate<1.3" huggingface_hub \
  rapidfuzz matplotlib pytest packaging ninja "setuptools<70" wheel
python -c "import torch; v=torch.version.cuda; print('torch', torch.__version__, 'cuda', v); assert v.startswith('12.1'), v"
pip install --no-build-isolation names==0.3.0

# Compile only for the GPUs we use (A100 = 8.0, L4 = 8.9) if no prebuilt wheel matches.
export TORCH_CUDA_ARCH_LIST="8.0;8.9" MAX_JOBS=6
pip install --no-build-isolation causal-conv1d==1.5.0.post8
pip install --no-build-isolation mamba-ssm==2.2.4
# Only needed for state-spaces/transformerpp-2.7b and mamba2attn-2.7b. Not fatal if it fails.
pip install --no-build-isolation flash-attn==2.7.0.post2 || echo "WARNING: flash-attn failed; skip Transformer++/hybrid"

python - <<'PY'
import torch, transformers, mamba_ssm, causal_conv1d
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__, "mamba_ssm", mamba_ssm.__version__)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except ImportError:
    print("flash_attn MISSING")
PY
echo "INSTALL OK"
INNER
