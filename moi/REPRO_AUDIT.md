# Mamba/LSTM synthetic reproduction audit

This work is isolated in `moi/`; the released source under `synthetic_exps/` is not edited.
The runner reuses its tokenizer, model factory, task serialization conventions, and masked
cross-entropy, while logging the actual online examples drawn by every update. Runs checkpoint
every 200 optimizer updates and on Slurm preemption/termination signals.

## Code and paper comparison

| Detail | Paper/handoff | Released implementation | `moi` runner / status |
|---|---|---|---|
| Models | Mamba and LSTM | Both available; defaults are not paper depths | Both supported; Mamba defaults to 24 layers, LSTM to 4 |
| Vocabulary | Text says 30; listed alphabet plus BOS/EOS/COPY totals 29 | 26 letters plus `$`, `|`, `.`, `*`; IDs 0–29 | Same 30 IDs; pad is included and ignored by loss |
| Online data | Examples packed into contexts | New strings sampled on each dataset access | Same online behavior; generated, complete, and excluded counts are distinct |
| Copy serialization | Copy source and target | `$source|source.` | Same |
| Prefix lookup | Handoff describes prefix key | `$key|source|answer.` | Same serialization; key selection is constrained to unique keys |
| Suffix lookup | Handoff describes suffix key | `$source|key+answer.` | Same serialization; key selection is constrained to unique keys |
| Retrieval ambiguity | Intended unique-key retrieval | Released sampler checks that some unique key exists, then may sample a repeated key | Modified: sample only a unique key; recorded as a repository bug fix |
| Loss | Labels/answer tokens | Shifted next-token CE, answer plus EOS masked | Same task mask convention and shift; per-update target-token counts logged |
| Optimizer | Appendix values need final cross-check | Original defaults differ; old loop has epoch/step defects | AdamW and explicit schedule args; exact paper recipe remains configurable |
| Updates | Appendix gives epoch counts but not optimizer updates per epoch | `CopyDataset.__len__` defaults to 1,000; legacy `train_utils.train` hardcodes one outer epoch and does not faithfully honor the requested schedule | Uses 1,000 updates as one repository dataset pass; exactly `epochs * steps_per_epoch`; explicitly recorded as a repository convention, not a paper specification |
| Evaluation | Exact match and character accuracy | Original eval is teacher-forced and drops max length | New runner performs greedy generation, evaluates explicit inclusive lengths |
| Context | S1/S2 values in handoff | Original `eval_context_len` is ignored | Training context is explicit; autoregressive evaluation uses the full generated prompt |
| Seeds | Three requested | Original entry point has no seed controls | Python, NumPy, PyTorch CPU/CUDA seeded; each run writes separate files |
| Counting | Individual examples required | Original pipeline has no counts | Per-update and per-epoch counts include complete examples, generated examples, exclusions, tokens, and context capacity |

Unique examples are not counted: generation is online and a repeated string can occur by chance.
“Individual examples processed” means complete serialized task examples used in a gradient
update. It is not the number of packed contexts. Truncated final examples are recorded as
generated and excluded; only complete examples increment the consumed-example count.

## Remaining paper ambiguities

- The handoff reports S1 maximum source length 300, context 620, Mamba 15 epochs, and LSTM
  300 epochs. Steps per epoch are not established in the paper material reviewed here; 2,000
  comes from repository defaults and must be described as an assumption.
- The paper describes S2 training on strings of length at most 50 until the models are perfect
  in-distribution, then evaluation through length 1,000. The runner supports an optional
  perfect-exact-match stopping rule at length `max_train_len`, with `--epochs` as the cap. This
  operational check uses a fresh `--eval_examples` sample and should be reported as such.
  Verify the paper's exact evaluated length grid and minimum training length before claiming
  reproduction. Evaluation prompts are allowed to exceed the training context.
- The handoff reports S4/S5 train lengths through 30 and eval through 100. Exact key lengths,
  answer-length constraints, batch counts, and training budgets still need paper appendix
  confirmation. The runner exposes these as arguments rather than guessing.
- The handoff notes an evaluation batch discrepancy (10×128 in the main text versus 10×64 in
  the appendix). This runner's `--eval_examples` defaults to 640; change only with a documented
  decision.
- LSTM dropout 0.65 is inherited from the released model factory and is not stated in the
  paper. Override with `--dropout` if the team chooses another setting.

## Configuration command templates

Run from the repository root. Each command should use a distinct output directory per task,
model, and seed. The Slurm launcher is in `moi/hpc/`; it submits independent single-A100 jobs
in S1 → S2 → S4 → S5 order. The first pass uses seed 1 only: S1's Mamba S=32 run and LSTM
baseline start first. Results default under `$WORK_DIR/synthetic_copy/moi/results`, alongside
the original synthetic-copy runs. If required by the account, set `MOMOI_ACCOUNT` to an
allocation you can charge. From the HPC login node:

```bash
cd /scratch/$USER/nlp-copy-repro
source moi/hpc/config.sh
export MOMOI_ACCOUNT=ds_ga_1011-2026fa
bash moi/hpc/submit_priority.sh s1-core
# After S1 and the runtime budget check, continue one tier at a time:
bash moi/hpc/submit_priority.sh s2
bash moi/hpc/submit_priority.sh s4
bash moi/hpc/submit_priority.sh s5
```

Do not use `all` when preserving execution priority: it queues all eight first-pass runs at
once. Run `s1-core`, then `s2`, `s4`, and `s5` after checking progress and remaining time. Each
tier submits two independent seed-1 jobs. `more-seeds` submits the 16 seed-2/seed-3 follow-up
runs. Each job requests one A100, 8 CPUs, 64 GB RAM, and 12 hours. Checkpoints are written every
200 updates and on Slurm termination signals; resubmitting a failed tier resumes from its
checkpoint. State dimensions 128 and 256 use microbatch 32 with two accumulated microbatches.
No job has been submitted from this workstation because it has no Slurm client or HPC mount.

For tasks with multiple evaluation lengths, the runner evaluates the in-distribution length
each epoch and the full length grid once at the stopping/final epoch. This avoids repeating the
long autoregressive OOD evaluation after every LSTM epoch. S1 has one evaluation length and
continues to evaluate it each epoch.

`CopyDataset.__len__` defaults to 1,000 and `get_train_dataset()` does not override it. A full
iteration of that online dataset therefore yields 1,000 batches/updates; each item is already a
batch of 64 packed contexts. The legacy training loop has an epoch-count bug, while the separate
`run_train.py` runner uses a custom `--steps=2000` default and indexes item zero repeatedly. The
`moi` runner uses 1,000 updates as one repository dataset pass. This is the clearest
repository-based operationalization of an epoch, but the paper does not state updates per epoch.
Under it, the Appendix budgets correspond to 15,000 Mamba updates and up to 300,000 LSTM
updates. S2 stops early at perfect in-distribution exact match or reports that the criterion
was not reached within its paper-aligned epoch budget.

The commands below document the chosen recipes; verify the paper-specific epoch, key length,
and answer length decisions against the appendix before submitting all tiers.

```bash
# S1 long copy: repeat for model=mamba/lstm and seed=1,2,3.
python3 moi/run_experiments.py --task copy --model mamba --seed 1 \
  --output_dir moi/results/s1/mamba_s32_seed1 --max_train_len 300 \
  --min_train_len 1 --context_len 620 --epochs 15 --steps_per_epoch 1000 \
  --eval_lengths 300

# S2 length generalization: repeat for both models and three seeds.
python3 moi/run_experiments.py --task copy --model lstm --seed 1 \
  --output_dir moi/results/s2/lstm_seed1 --max_train_len 50 \
  --min_train_len 5 --context_len 420 --epochs 300 --steps_per_epoch 1000 \
  --stop_on_perfect --eval_lengths 37,50,100,200,500,1000

# S4 suffix lookup; confirm n-gram length and budget with the paper appendix.
python3 moi/run_experiments.py --task suffix_ngram --model mamba --seed 1 \
  --output_dir moi/results/s4/mamba_seed1 --n_gram 3 --max_train_len 30 \
  --min_train_len 5 --context_len 420 --epochs 15 --steps_per_epoch 1000 \
  --eval_lengths 10,30,50,70,100

# S5 prefix lookup; confirm n-gram length and budget with the paper appendix.
python3 moi/run_experiments.py --task prefix_ngram --model lstm --seed 1 \
  --output_dir moi/results/s5/lstm_seed1 --n_gram 3 --max_train_len 30 \
  --min_train_len 5 --context_len 420 --epochs 15 --steps_per_epoch 1000 \
  --eval_lengths 10,30,50,70,100

# S1 Mamba state-size sweep: repeat the command for each state and seed.
python3 moi/run_experiments.py --task copy --model mamba --seed 1 \
  --state_dim 16 --output_dir moi/results/s1_sweep/mamba_s16_seed1 \
  --max_train_len 300 --min_train_len 1 --context_len 620 --epochs 15 \
  --steps_per_epoch 1000 --eval_lengths 300
```

For state dimensions 128 and 256 on a 40 GB A100, use `--batch_size 32 --grad_accum 2`
to keep the effective packed-context batch at 64. The runner accepts one configuration per
process. These templates do not launch full runs.
