#!/bin/bash
#SBATCH --job-name=download
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=03:00:00
# Pre-downloads every model, the tokenizer and the C4 shard on a CPU node, so GPU jobs
# don't spend GPU-hours downloading. Usage: sbatch ... download.sbatch [model ids...]
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pretrained_exps/hpc/config.sh"
MODELS="${*:-EleutherAI/pythia-410m EleutherAI/pythia-1.4b EleutherAI/pythia-2.8b state-spaces/mamba-130m state-spaces/mamba-370m state-spaces/mamba-1.4b state-spaces/mamba-2.8b state-spaces/mamba2-130m state-spaces/mamba2-370m state-spaces/mamba2-780m state-spaces/mamba2-1.3b state-spaces/mamba2-2.7b state-spaces/transformerpp-2.7b state-spaces/mamba2attn-2.7b EleutherAI/pythia-160m}"
in_env python - $MODELS <<'PY'
import sys
from huggingface_hub import snapshot_download, hf_hub_download
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
for m in sys.argv[1:]:
    try:
        snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.model"])
        print("OK", m, flush=True)
    except Exception as e:
        print("FAILED", m, repr(e), flush=True)
hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
print("OK allenai/c4 shard")
PY
