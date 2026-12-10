# Notes

Overview of this repo for the team: what each part does, how to run it, and known bugs in the original code.

## What this is

Research code for the paper "Repeat After Me: Transformers are Better than State Space Models at Copying" (arXiv:2402.01032). There are two independent experiment folders, each with its own flat `main.py` + `*_utils.py` modules:

- `synthetic_exps/`: trains small models from scratch on toy string tasks, then evaluates them in-distribution and on longer lengths.
- `pretrained_exps/`: evaluation only, run on pretrained Mamba and Pythia checkpoints from the HF Hub.

There is no build system, test suite, linter or requirements file. "Tests" here means running the experiments.

## Environment

The code needs Linux plus an NVIDIA GPU: `'cuda'` is hardcoded throughout, and `mamba-ssm` / `causal-conv1d` are CUDA-only. It will not run on this Windows machine unless you use WSL or a remote GPU. Dependencies: `causal-conv1d>=1.1.0`, `mamba-ssm`, `names`, PyTorch 1.12+, CUDA 11.6+, `transformers` 4.35+, `datasets` 2.14+, plus `accelerate`, `wandb` (imported but unused), `matplotlib` and `tqdm`.

## Running

Each folder uses flat imports (`from model_utils import ...`), so run the script by its path. Python then puts the script's own folder on `sys.path`.

```bash
# Synthetic: train + eval (README says synthetic_tasks/, but the real folder is synthetic_exps/)
python3 synthetic_exps/main.py --model T_rope --train_task copy --eval_task copy \
    --min_train_len 5 --max_train_len 20 --min_eval_len 20 --max_eval_len 21

# Quick smoke run: shrink the model and the number of steps
python3 synthetic_exps/main.py --model T_rope --train_task copy --eval_task copy \
    --layers 2 --hidden_size 128 --heads 4 --steps 50 --min_eval_len 10 --max_eval_len 12

# Pretrained: run from inside pretrained_exps/ (squad loads ./dir_counter_lengths/... relative to cwd)
cd pretrained_exps && python3 main.py --model state-spaces/mamba-370m --eval_task phone_book \
    --min_eval_len 20 --max_eval_len 20
```

Choices: synthetic `--model` ∈ `T_rope, T_nope, T_alibi, T_hard_alibi, mamba, lstm`; `--train_task` ∈ `copy, prefix_ngram, suffix_ngram`; `--eval_task` adds `duplicate_ngram`. The n-gram tasks need `--n_gram > 0`. Pretrained `--eval_task` ∈ `c4_copy, phone_book, squad`.

## Architecture

### Synthetic pipeline (`synthetic_exps/`)
`main.py` runs these steps at module level, with no `if __name__` guard: `get_tokenizer` → `get_train_dataset` → `get_model` → `train` → `save_model` → `evaluation`.

- **Tokenizer** (`data_utils.get_tokenizer`): character level. Letters `a..` up to `--vocab_size` (max 26), then 4 symbols: `$` BOS, `|` separator, `.` EOS, `*` pad (also the CE `ignore_index`).
- **String formats** (`sample_str`): copy `$abc|abc.`; prefix_ngram `$<ngram>|<str>|<answer>.`; suffix_ngram `$<str>|<ngram><answer>.`. `get_score` in `test_utils.py` parses these same formats back to find the answer span. If you change one, change the other.
- **Datasets** are not torch `Dataset`s. `CopyDataset.__getitem__` ignores `idx` and returns a whole freshly sampled batch dict (`input`, `input_ids`, `mask`). Iterating with `enumerate(dataset)` never ends, and the training loop stops after `epochs*steps` steps. Training packs several examples into each `context_len` window. Evaluation pads a single example with `*`. `mask` marks the answer tokens, and only those count toward the loss and accuracy.
- **Constraint**: `context_len` must be greater than `2*max_len`, or the dataset raises an error.
- **Models** (`model_utils.get_model`): `T_rope` is stock HF `GPTNeoXForCausalLM`. `T_nope`, `T_alibi` and `T_hard_alibi` are forks of the HF GPT-NeoX modeling code in `models/` with the attention changed. Hard-ALiBi masks the first `num_masked_heads` heads so that head `i` attends only to the last `i+1` tokens; it reads `num_masked_heads` from the config. Mamba is `mamba_ssm.MambaLMHeadModel`, and LSTM is the custom `models/lstm.py`.
- **Per-model forward differences** are handled with `if args.model == ...` branches in both `train_utils.train` and `test_utils.evaluation`. LSTM needs `init_hidden` and returns `(logits, state)`; Mamba returns a tuple (`[0]`); the HF models return `['logits']`. A new model type needs branches in both places.
- **Evaluation** in `test_utils.evaluation` is teacher-forced: one forward pass and argmax. Appendix A says inference is greedy decoding. `run_train.py` logs both.
- `save_model` writes to `./output_dir/<run-name>/`, relative to cwd, and the name omits `state_dim` and the seed, so a state-size sweep overwrites itself. HF models use `save_pretrained`; mamba and lstm use `torch.save(model)`. The resumable sweep uses `synthetic_exps/run_train.py` and `synthetic_exps/hpc/` instead. See `synthetic_exps/COPY_REPRO.md`.

### Pretrained pipeline (`pretrained_exps/`)
- The tokenizer is always `EleutherAI/gpt-neox-20b`, shared by Pythia and Mamba. Mamba loads in fp16 on cuda; Pythia loads with `device_map="auto"`.
- Each task in `test_utils.py` builds prompts one at a time and calls `model.generate` greedily. The Mamba and HF `generate` signatures differ (`cg=True` vs. `attention_mask`), so each task has two lambdas. Predictions are cut at `\n` or `\n\n` and compared with exact match. SQuAD also computes F1 (`qa_evaluation_utils.py`).
- `c4_copy` streams `load_dataset("c4","en",split="train[:10%]")`, which is a large download. `phone_book` builds random entries with the `names` package. `squad` uses the pre-bucketed `dir_counter_lengths/squad/dictionary_squad.json`, which maps a context length to `{context: [[question, [answers]], ...]}`.

## Known quirks and bugs (as found in the code)
- `synthetic_exps/test_utils.evaluation` uses `np.arange(min_eval_len, max_eval_len)`, so it **excludes** `max_eval_len`. The README example with min=max=20 evaluates nothing. The pretrained evaluations use `+1` and include it.
- `--eval_context_len` is parsed but never used. `get_eval_dataset` uses `args.context_len`.
- `--epochs` is ignored inside `train()`, which hardcodes 1 loop, though it still sets the total step count.
- `pretrained_exps/main.py` passes the undefined name `pipeline` to `squad_evaluation` instead of `model`. `--eval_task squad` raises a `NameError` until this is fixed.
- `phone_book_evaluation` prints `str_acc_batch[jj]/count_questions` before incrementing `count_questions`, so the first print divides by zero (numpy gives a warning plus inf/nan; the final result is unaffected).
- `train()` breaks with `if step > num_training_steps` at the bottom of the body, so it applies one extra update. The logged loss average is reset every 50 steps and never printed.
- `CopyDataset` rejects a context only when `context_len <= 2 * max_len`. A copy string is `2 * max_len + 3` tokens (`$`, `|`, `.`), so a context of `2 * max_len + 1` passes the check and the longest strings are truncated and fully masked.
- `LSTM.init_weights` assigns an `(H, H)` tensor into `all_weights`, which is a freshly built list of the real parameters. The assignment does not change those parameters. `weight_ih` stays at its PyTorch shape `(4H, H)`.
- Training on `duplicate_ngram` never sets `example_mask_tmp`, so that task raises `NameError`.
- Character accuracy is `matches / max(len(gt), len(pred))` with `zip` stopping at the shorter string. Teacher-forced scoring slices the prediction to `len(gt)`, so the lengths match and the score is matches over the answer length. Exact match is equality of that span. The span starts at the separator because logit `t` predicts token `t+1`.
