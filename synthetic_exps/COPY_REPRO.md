# Synthetic copy: Mamba state size and the LSTM baseline

Paper: Jelassi, Brandfonbrener, Kakade, Malach, *Repeat After Me: Transformers are Better than State Space Models at Copying*, arXiv:2402.01032.

This file is the methodology, the measurement protocol, and the discussion for the from-scratch copy experiments. Numerical cells are filled by the jobs. After they finish:

```bash
bash synthetic_exps/hpc/status.sh
sbatch --account=$ACCOUNT --partition=$PART_CPU synthetic_exps/hpc/analyze.sbatch
# writes $SYN_ROOT/figures/RESULTS.md and the plots
```

`main.py` is unchanged. Training for the sweep is `synthetic_exps/run_train.py`.

## How to launch

The jobs use the same overlay as the pretrained evals (`pretrained_exps/hpc/setup_env.sh`, conda env `copy`). Every job bills `csci_ga_3033-2026fa` on NYU HPC Cloud Bursting (Open OnDemand, https://ood.burst.hpc.nyu.edu/, NYU VPN off campus). GPU runs use `c12m85-a100-1` (one A100 40GB). CPU runs use `n2c48m24`. The two-GPU partition is `c24m170-a100-2`.

```bash
# optional: 20-step Mamba plus the CPU checks, on a GPU node
bash synthetic_exps/hpc/submit.sh a100 smoke.sbatch

# One seed: 5 Mamba state sizes and the LSTM. Already queued or finished jobs are skipped.
bash synthetic_exps/hpc/submit_seed1.sh   # account csci_ga_3033-2026fa
bash synthetic_exps/hpc/submit_seed2.sh   # account ds_ga_1011-2026fa
bash synthetic_exps/hpc/submit_seed3.sh   # account ds_ga_1011-2026fa
# All 3 seeds:
bash synthetic_exps/hpc/submit_sweep.sh          # strings of length ≤ 300 (Figure 1a / 9a)
bash synthetic_exps/hpc/submit_sweep.sh short    # strings of length ≤ 30 (Figure 9b / 9c)
```

Each job is 12 hours, writes `checkpoint.pt` every 200 steps (and on `SIGUSR1`), and exits immediately if `DONE` is already in its directory. Run the same `submit_sweep.sh` again after a timeout. Names already in the queue are skipped. A `FAILED` file (non-finite loss) is skipped until you delete it.

Outputs live on scratch: `$SYN_ROOT/runs/<tag>/<run>/` with `config.json`, `train_log.jsonl`, `eval_log.jsonl`, `status.json`, `checkpoint.pt`, and `DONE`.

## Claims this experiment is aimed at

| Claim | Where | What we run |
|---|---|---|
| Mamba state size was swept over S ∈ {16, 32, 64, 128, 256}, and S = 32 was best | Appendix A | 5 sizes × 3 seeds, everything else fixed |
| On strings of length ≤ 300, character accuracy rises more smoothly than exact match, and an LSTM does not learn the task in the plotted sample budget | Figure 1a, Figure 9a | `submit_sweep.sh` (long) |
| On strings of length ≤ 30, Mamba learns with fewer samples and an LSTM can learn if it is trained much longer | Figure 9b, 9c | `submit_sweep.sh short` |
| Inference is greedy decoding at temperature 0 | Appendix A, "Decoding algorithm" | greedy eval in `run_train.py` |
| A fixed-size state cannot represent uniform copying once the string has more bits than the state | Theorem 2.6, Corollary 2.8 | interpretive, not a separate run |

Transformers are out of this sweep. The paper's "100× fewer samples than the best GSSM" claim needs the transformer arm, which is not in these 18 jobs.

## Methodology

### Task

A training string is `$` + source + `|` + source + `.`. The source is a uniformly random string over `a…z`. Its length is drawn uniformly from `min_train_len` to `max_train_len` inclusive. The paper says "length ≤ L" and does not state the minimum; we use 1. The code default is 5.

`$` is BOS, `|` is the copy token, `.` is EOS, `*` is pad and the cross-entropy ignore index. With `--vocab_size 26` the tokenizer has 30 ids: 26 letters plus those four symbols. The paper says the token set has size 30 and then lists 26 letters plus BOS, EOS, and COPY, which is 29 symbols. The released tokenizer is the 30-id one, including pad.

During training, several strings are packed into a context window. A string that does not fit at the end is truncated and its mask is all zeros, so it contributes neither loss nor to the example count. Evaluation does not pack. One string is padded with `*` to the context length, and the pad mask is 0.

The loss is next-token cross-entropy on the shifted sequence. The mask is shifted with the labels. For the copy format the supervised targets are the answer characters and the final `.`. The source and the separator are not in the loss. This matches the paper's statement that the loss is applied to the labels rather than to the whole string. Whether EOS itself is a "label" is not stated; the code includes it, and so do we.

### Models, with every knob except state size held fixed

| | Mamba | LSTM |
|---|---|---|
| Layers | 24 (Appendix A; the code default is 12) | 4 (Appendix A; the code default is 12) |
| Width | 1024 | 1024 |
| State size | 16, 32, 64, 128, 256 | hidden state is the width, 1024 |
| Dropout | none | 0.65, which `get_model` hardcodes and the paper never mentions |
| Seeds | 1, 2, 3 | 1, 2, 3 |

Mamba's `d_state` is passed as `ssm_cfg={"d_state": S}`. Parameter count still grows with S, because `A` and the B/C projections depend on it. `config.json` records `n_params` so the sweep can be read with that growth visible. We do not resize the width to hold the parameter count constant; the paper holds layers and width constant and sweeps S.

### Optimization

AdamW, learning rate `5e-5`, weight decay `0.1`, linear decay, 300 warmup steps, gradient clip `1.0`. Betas and epsilon are the PyTorch AdamW defaults `(0.9, 0.999)` and `1e-8`; the paper does not state them.

The paper says a learning-rate sweep `{5e-5, 1e-4, 5e-4}` was run for Mamba and LSTM and does not say which value won. The sweep here uses `5e-5` for every run, the value stated as the training learning rate, so state size is the only Mamba factor that changes.

Batch size 64. Appendix A says evaluation is 10 batches of 64. Section 3.1 says 10 batches of 128. We follow the appendix.

State 128 and state 256 do not fit batch 64 on a 40GB A100: the forward or the selective-scan backward allocates about 39GB. Those six runs use microbatch 32 accumulated over 2 backwards, then one Adam step with a single gradient clip. The loss is the mean of the two microbatch means. Eval for those runs is 20 batches of 32, which is the same 640 strings. The logged line `batch 32 x2` marks them. State 16, 32, and 64 stay at a true batch of 64.

One epoch in this runner is `--steps` optimizer updates, default 2000, which is the code's `--steps` default. The paper says Mamba is trained for 15 epochs and the LSTM for 300, and it never defines how many updates an epoch contains. Total updates are therefore 15 × 2000 = 30,000 for Mamba and 300 × 2000 = 600,000 for the LSTM. The authors' `train()` also multiplies `epochs * steps` and then forces the loop counter to 1, so the product is the right reading of their CLI. It is not a reading that the paper states on its own.

The authors' loop checks `step > num_training_steps` at the bottom of the body, so it takes one extra step. This runner stops at exactly `epochs * steps`.

Context length is 620 for the long task and 420 for the short task (Appendix A: 620 for Figure 1a, 420 otherwise). A length-300 copy string is 603 tokens, and 620 holds it. The dataset's own check only requires `context > 2 * max_len` (600), which is three tokens short of the real string.

There is no accuracy early stop. The paper trains a fixed budget. We train that budget and record the first eval at which character accuracy reaches 99%, if it does.

### What is counted

- **Optimizer step.** One AdamW update on one packed batch.
- **Training example.** One complete copy string: its EOS token is inside the loss mask. Truncated tails are not counted. This is the x-axis of the learning curves.
- **Supervised tokens.** The number of 1s in the shifted mask (answer characters plus EOS dots).

The paper's plots say "samples" and also say that one packed batch contains many instances. They do not say which of these counters the x-axis uses. We log all three.

### Metrics

Both scores are computed on the answer span only. EOS, the source, and the separator are excluded. That matches `test_utils.get_score` and the paper's definition of error on the L generated tokens.

**Exact match** is 1 when the predicted answer equals the source.

**Character accuracy** is the authors' formula: the number of equal characters, walking the two strings in lockstep and stopping at the shorter one, divided by the longer length. On these evals the prediction is cut to the answer length, so this is the fraction of answer positions that match. It is position-wise. A one-character deletion makes every later character wrong. It is not an edit similarity.

Uniform chance, if every predicted character were an independent random letter, is `1/26 ≈ 3.8%`. Exact match on a length-300 string is `26^-300`.

**Teacher-forced** accuracy is what `test_utils.get_score` implements. The model sees the whole string, including the ground-truth answer, in one forward pass. Logit `t` predicts token `t+1`, and the scored slice starts at `|`, which is the token before the answer. Under a causal model this does not show the model the character it is about to predict. It does show the model the ground-truth answer characters it has already predicted. A mistake therefore does not change the next input.

**Greedy** accuracy is Appendix A's decoding rule: from the prompt `$source|`, take argmax one token at a time for `len(source)` steps, and score that string. Mamba uses `generate` with `top_k=1`. The paper says temperature 0; with a single candidate the temperature does not change the choice, and passing 0 into the Mamba sampler is unstable, so the call uses temperature 1 and `top_k=1`. The LSTM steps its own hidden state. The 99% figure uses this greedy character accuracy, at length `max_train_len` (300 in the long setting, 30 in the short one). Teacher-forced accuracy is logged beside it because that is the number the released evaluation code would have reported.

Eval data uses its own RNG, so the training stream does not depend on how often we evaluate. Teacher-forced eval runs every 200 steps, greedy eval every 2000 steps (once per epoch under the 2000-step reading), and both run on the final step. Each of those evals is 10 batches of 64, mean and population standard deviation across batches, which is `np.std` in the authors' code (`ddof=0`).

Seeds set Python, NumPy, and PyTorch before initialization. Checkpoints store the model, AdamW, the schedule, and both RNGs. A resumed job continues the same data stream. CUDA kernels can still be non-bitwise, so two fresh runs with one seed on different GPUs need not match digit for digit. The three seeds are different initializations and different data orders.

## Pipeline checks

`synthetic_exps/tests/test_copy_pipeline.py` and `test_resume.py` cover the following, and they passed on CPU:

- The tokenizer is `a…z` plus `$ | . *`, 30 ids, and it round-trips.
- `rand_num` draws only from the requested prefix of the alphabet, at the requested length.
- Copy strings have the form `$source|source.`
- In a packed window the mask is 0 on `$source|` and 1 on `source.`. A tail that does not fit is stored and masked with 0. After the training shift, the supervised targets are the answer and the dots, not the source.
- Eval pads with `*` and does not supervise the pad.
- `get_score` scores a perfect copy when prediction `t` equals token `t+1`, and scores 0.5 / exact-match 0 when the second answer character is wrong. Scoring the unshifted ids would not give an exact match. The alignment in the released code is the causal one.
- `np.arange(min_eval_len, max_eval_len)` drops `max_eval_len`. Equal endpoints evaluate nothing. This runner uses an inclusive range; the in-training number is exactly `max_train_len`.
- A context of `2 * max_len + 1` passes the authors' check and cannot hold the longest string (603 tokens at length 300). We refuse a context that cannot hold it.
- `LSTM.init_weights` does not replace `weight_ih_l0`. That parameter keeps the PyTorch shape `(4H, H)`.
- An LSTM run stopped at step 3 and resumed matches an uninterrupted run of 6 steps on loss, example count, and supervised-token count. The log contains steps 1…6 once each, not 7.

## Discrepancies and underspecified choices

| Topic | Paper | Released code | This sweep |
|---|---|---|---|
| Mamba depth | 24 layers, width 1024 | default 12 layers | 24 |
| LSTM depth | 4 × 1024, about 40M parameters | default 12 layers, dropout 0.65 | 4 layers, dropout 0.65 |
| State size | sweep, best S = 32 | default 32, and the checkpoint path ignores S | sweep, path includes S and seed |
| Learning rate | 5e-5, plus an unreported sweep for Mamba and LSTM | default 1e-5 | 5e-5 for every run |
| Warmup | 300 | hardcoded 100 | 300 |
| Weight decay | 0.1 | 0.1 | 0.1 |
| Grad clip | not stated | 1.0 | 1.0 |
| Batch | 64 | default 8 | 64 |
| Eval | Appendix: 10 × 64. Section 3.1: 10 × 128 | default 3 × 8 | 10 × 64 |
| Epoch | 15 for Mamba, 300 for LSTM. "A batch of 64 at each epoch." Steps per epoch not stated | `epochs * steps`, then the loop variable is forced to 1. Default steps 2000, default epochs 1. The loop takes one extra step | 2000 steps × the paper's epoch counts, exactly that many updates |
| Context | 620 (Figure 1a), 420 otherwise | default 220. The fit check ignores the three special tokens. `--eval_context_len` is unused | 620 or 420, and the string must actually fit |
| Minimum length | "≤ L", minimum not stated | default 5 | 1 |
| Vocab | "size 30", list adds to 29 | 26 letters + 4 specials = 30 | the code's 30 |
| Decoding | greedy, temperature 0 | teacher-forced argmax in `test_utils.py` | both, 99% uses greedy |
| Seeds | not stated | none | 1, 2, 3 |
| Stopping | fixed epochs | fixed steps | fixed steps, and we record the 99% crossing |
| LSTM init | not stated | the custom uniform init does not land on the parameters | same code path, so PyTorch's default LSTM init |

## Results

The jobs write the numbers. `analyze.py` turns them into:

- `learning_curves_char.png` — Mamba, one curve per state size, mean ± std across seeds, against the LSTM. Left panel teacher-forced, right panel greedy. The horizontal lines are uniform chance and 99%.
- `loss_curves.png` — masked next-token loss against examples, one line per seed.
- `mamba_state_size.png` — final greedy character accuracy and exact match against state size.
- `examples_to_99.png` — examples until greedy character accuracy hits 99%. A seed that never hits it is drawn as a cross at zero.
- `exact_vs_char.png` — final greedy exact match against final greedy character accuracy.
- `seeds.png` — the three seeds drawn separately for each configuration.
- `summary.csv` and `RESULTS.md` — per seed: steps, examples, both accuracies, whether 99% was reached, examples to get there, and the final character accuracy when it was not.

Paste `RESULTS.md` under this heading once it exists. Until then the result of this reproduction is the measurement setup above, not an accuracy.

## Discussion

The theory does not, by itself, predict that these Mamba models fail at length 300. Corollary 2.8 says a generalized state-space model needs on the order of `L log |alphabet|` bits to copy a uniform string. For L = 300 and 26 letters that is about 1,410 bits. Even S = 16, spread across 24 layers and a width of 1024, is far more bits than that if the state were used as a raw memory. Section 3 says the practical question is whether the model learns to use that memory. The state-size sweep is the empirical version of that question: if accuracy rises from 16 to 256, capacity was the binding constraint; if the curves sit on top of each other, or if 32 wins as Appendix A reports, extra state did not become extra copying ability within this budget.

Read each seed as one of three outcomes, using the greedy character curve and the loss curve together:

- The curve crosses 99%. Record the example count. The model learned the task, and the count is the sample complexity.
- The curve and the loss are both still moving at the last step. The run does not support "cannot learn." It supports "the budget ended first." The LSTM's budget is already 20× the Mamba budget (300 epochs against 15). Figure 9b's "100× more data" claim is about short strings and is a comparison against transformers, which this sweep does not train.
- The loss has flattened and character accuracy has flattened well below 99%, near the 3.8% chance line or at some partial-copy plateau. That is evidence the configuration failed to learn copying under this recipe, not merely that it was stopped early.

Exact match will jump later than character accuracy, which is the relationship Figure 1a and Figure 9a are drawn to show. A model can get a large fraction of characters right and still miss exact match on a length-300 string. `exact_vs_char.png` is that comparison at the end of training.

Teacher-forced character accuracy is an upper bound on the greedy number, because the model is fed the correct preceding answer characters. If the two curves separate, the model is using those revealed characters and the released evaluation would overstate greedy copying. Report both, and treat the greedy curve as the one Appendix A describes.

Seed spread matters for the S = 32 claim. If the three seeds at a given state size disagree by more than the gap between state sizes, the ranking is not stable and "S = 32 is best" is not reproduced. If all five state sizes finish within a few points of each other, increasing the state did not improve copying.

The LSTM is smaller (4 layers, on the order of 40M parameters against Mamba's ~160M) and it is trained with dropout 0.65, which is not in the paper. A weak LSTM result is therefore ambiguous: it may be the architecture, the dropout, or the budget. The parameter count and the dropout are recorded so that ambiguity stays visible. The custom LSTM initialization in `models/lstm.py` does not actually run, so these LSTMs use PyTorch's default initialization.

## Shared table row

| Experiment | Claim | Status | Notes |
|---|---|---|---|
| Copy data format, mask, and `get_score` | Strings `$src\|src.`, loss on the answer, character accuracy and exact match | Reproduced as a code check | Causal alignment of `get_score` is correct. See the bugs below for the eval-length off-by-one, the context check, and the dead LSTM init. |
| Greedy copying metric | Appendix A: greedy decoding | Partially reproduced | Released `test_utils.py` is teacher-forced. This runner logs greedy and teacher-forced. |
| Mamba S ∈ {16, 32, 64, 128, 256}, best is 32 | Appendix A | Pending the 15 runs | Other settings fixed. Fill from `RESULTS.md`. |
| LSTM does not learn length-300 copying at character level in the Figure 9a budget | Figure 9a | Pending the 3 runs | Budget is the paper's 300 epochs under the assumption that an epoch is 2000 code-steps. Dropout 0.65 is inherited from the code and is not in the paper. |
| Transformers need ~100× fewer samples than GSSMs | Section 3.2, Figure 1a | Not in this sweep | No transformer arm. |

## Bugs in the released training and eval code

These are left in place in `main.py`, `train_utils.py`, and `test_utils.py`. The sweep runner avoids the ones that would make the 18 runs incomparable or unresumable.

1. `test_utils.evaluation` uses `np.arange(min_eval_len, max_eval_len)`, so `max_eval_len` is never evaluated. `min == max` evaluates nothing. The README's length-20 example hits this.
2. `--eval_context_len` is parsed and never read. Eval uses `--context_len`.
3. `train()` sets `num_train_epochs = 1` after computing `epochs * steps`, and the `break` is at the bottom of the loop, so the run takes `epochs * steps + 1` updates.
4. The running-loss buckets reset every 50 steps and are never written out.
5. `save_model` for Mamba and LSTM omits `state_dim` and any seed. Every state size and every seed would overwrite one directory.
6. There is no checkpoint, no RNG control, and no example counter, so a preempted job cannot resume and "examples to 99%" cannot be read off the released loop.
7. The context check compares `context_len` to `2 * max_len` and the copy string is `2 * max_len + 3` tokens.
8. `LSTM.init_weights` rebinds a temporary list returned by `all_weights`. The `(H, H)` tensor is discarded. `weight_ih` remains `(4H, H)`.
9. `duplicate_ngram` as a training task never builds a mask and raises `NameError`. Not used in this sweep.
10. Appendix A specifies greedy decoding. `test_utils.py` scores a single teacher-forced argmax.
