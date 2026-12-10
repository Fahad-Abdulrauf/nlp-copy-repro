# Pretrained-model evals (Fahad)

A new pipeline next to the authors' `main.py`, which it leaves untouched. It runs the same
tasks with the same prompts. It adds seeding, Mamba-2 and the 2.7B Transformer++/hybrid,
character-level metrics (extension C), prompt variants (extension D), resumable output
files and Slurm job files for NYU HPC Cloud Bursting.

| File | What it does |
|---|---|
| `run_eval.py` | Entry point: one model × one task × one prompt variant |
| `eval_tasks.py` | Prompt builders: phone book (+ variants), C4 copy (+ shuffles), SQuAD |
| `eval_models.py` | Loading + greedy generation for mamba_ssm, HF and CPU dummy models |
| `eval_metrics.py` | exact match, char accuracy, char similarity, prefix fraction, digit accuracy |
| `collect_results.py` | Merges every `summary.csv` into one file and plots a metric vs length |
| `tests/` | CPU checks with a dummy model (`python3 -m pytest pretrained_exps/tests -q`) |
| `hpc/` | Env setup, model download, smoke test and eval sbatch files |

## Run one eval

```bash
python3 pretrained_exps/run_eval.py --model state-spaces/mamba-370m --task phone_book \
    --variant standard --lengths 20 40 80
```

The output goes to `results/fahad/<exp>/<run>/`. The default `exp` is the task and the
default `run` is `<model>__<variant>`:

- `config.json`: the arguments, package versions, GPU, git commit and Slurm job id.
- `examples.jsonl`: one line per example with `pred`, `label`, every metric,
  `n_prompt_tokens`, `over_context` and the seed. It is not committed because it is large.
- `summary.json` / `summary.csv`: one entry per length and metric.
  `mean_over_batches ± std_over_batches` is the authors' statistic (3 batches of 32).
  `mean ± sem` is computed over all examples.

Running the same command again skips finished examples, so a preempted job resumes where
it stopped. Use `--overwrite` to start from scratch.

## Tasks and variants

**phone_book** (`--lengths` = number of entries). The answer is cut at the first `\n`.
| variant | prompt change vs the authors |
|---|---|
| `standard` | none. Same string as the authors' code (2 shots, `Name: number`) |
| `one_shot` | 1 shot (the paper's text says 1-shot, the code uses 2) |
| `zero_shot` | no shots |
| `sep_dash` | `Name - number` |
| `sep_is` | `Name's phone number is number` |
| `dashed_number` | numbers written `612-345-6789` (use `digit_acc` to compare) |
| `instruction` | one-line description of the task before the book |
| `query_first` | "I will ask for the phone number of X." before the book |

Every variant renders **the same book and the same query** for a given
(seed, length, batch, idx), so the comparisons are paired.

**c4_copy** (`--lengths` = tokens to copy). The answer is cut at the first `\n\n`.
`standard` and `random` are the authors' `text_order` options. `random` shuffles tokens
before decoding. `shuffled_words` is new: it shuffles whitespace-separated words.

**squad**: the authors' bundled, length-bucketed file. `--lengths` picks buckets
(default: all 20). The metrics are EM and F1 (the authors' normalized versions) plus
`char_sim`.

## Metrics (extension C)
They are computed on the same post-processed `pred`/`label` strings the authors compare.
- `exact_match`: `pred == label`, the authors' metric.
- `char_acc`: position-wise matching chars / len(label).
- `char_sim`: 1 − Levenshtein / max(len). A single dropped char costs one char, not the
  rest of the string.
- `prefix_frac`: correct prefix length / len(label), i.e. how far the model copies before
  its first error.
- `digit_acc` (phone book only): `char_acc` on digits only, ignoring formatting.

## Differences from the authors' code (log these in the report)
1. **Seeds.** The authors set none. Here each example is seeded from
   `(--seed, task, length, batch, idx)`, so every model sees identical prompts.
2. **C4 source.** The authors use `load_dataset("c4","en",split="train[:10%]")`, a
   deprecated id and a very large download that is reloaded every batch. Here the pool is
   the first 20k documents of `allenai/c4` `en/c4-train.00000-of-01024.json.gz`. The
   sampling inside the pool is unchanged: 10 random docs, a random token window.
3. **Precision.** The default `--dtype auto` keeps the authors' setup: the Mamba family in
   fp16 and Pythia in fp32 (the HF default). It is recorded in `config.json`.
   `--dtype bf16` makes them equal if you want that control.
4. **Early stopping for HF models.** Generation stops once the cut string (`\n` or
   `\n\n`) appears. The scored prediction is identical because it would be cut there
   anyway; it only saves time. mamba_ssm has no stopping hook, so it generates to
   `max_length` like the authors.
5. **Greedy decoding.** Mamba uses `top_k=1` instead of `temperature=0`. Both take the same
   argmax path in mamba_ssm.
6. **SQuAD** runs (the authors' `main.py` passes an undefined `pipeline`).
7. `over_context` marks prompts longer than the 2048-token pretraining context. Pythia
   phone books over ~180 entries are in that range.

## Cluster
See `hpc/` and the step-by-step instructions in the project thread. In short:
`setup_env.sh` (once) → `submit.sh cpu download.sbatch` (once) → `submit.sh l4 smoke.sbatch`
→ `submit_array.sh main hybrid variants` (job array, at most 3 GPUs at once, one model load per task) → `collect_results.py --plot ...`.
