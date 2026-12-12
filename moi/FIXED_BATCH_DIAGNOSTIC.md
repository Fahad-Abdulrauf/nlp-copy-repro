# Fixed-batch Mamba diagnostic

This short diagnostic checks whether the S1 Mamba training path can memorize a
single packed batch. It samples one batch with the repository's `CopyDataset`,
then reuses those exact sequences for each update. Its output is a debugging
artifact, not a paper result.

From the repository root on the NYU HPC login node, load the existing
environment configuration and submit the job:

```bash
source moi/hpc/config.sh
test -e "$OVERLAY" || { echo "Missing overlay: $OVERLAY"; exit 1; }
mkdir -p "$MOMOI_LOG_ROOT"
sbatch --account="$ACCOUNT" --partition="$MOMOI_PARTITION" \
  --output="$MOMOI_LOG_ROOT/overfit-%j.out" \
  moi/hpc/overfit.sbatch
```

The job requests one A100, 8 CPUs, 64 GB RAM, and up to two hours. The default
is 500 updates; set `MOMOI_OVERFIT_STEPS=1000` before `sbatch` for a longer
diagnostic. It checkpoints every 50 updates and resumes from the same output
directory if resubmitted.

Monitor it with:

```bash
squeue -u "$USER"
tail -f "${SCRATCH:-/scratch/$USER}/finalproject_effai/moi/results/logs/overfit-JOBID.out"
```

Replace `JOBID` with the job number printed by `sbatch`. Results are written to
`$MOMOI_OVERFIT_OUT`, or by default to
`$SCRATCH/finalproject_effai/moi/results/diagnostics/mamba_s32_seed1_fixed_batch/`:

- `config.json`: model and batch configuration
- `train_log.jsonl`: loss and fixed-batch exact/character accuracy
- `checkpoint.pt`: resumable model, optimizer, and the sampled batch
- `status.json` and `DONE`: job progress and completion marker

If re-running after an interrupted job, submit the same command with the same
output path. To start over, choose a new `MOMOI_OVERFIT_OUT` directory.
