# Transformer baseline on synthetic copy tasks

*Author: Nathan Seyoum. Covers: pipeline + unit tests, 3-seed baseline, learning-rate
sweep, and the prefix-vs-suffix lookup control.*

## Setup

All Transformer experiments use a GPT-NeoX decoder with rotary position embeddings
(RoPE): 12 layers, hidden size 1024, 16 attention heads (~160M params). The data is
the synthetic copy task from Jelassi et al. (2024): character strings over a 26-letter
alphabet plus 4 special tokens (`$ | . *`), presented as `<input> | <copy-of-input>`.
Models are trained with a label mask that supervises only the copied suffix, and scored
with teacher-forced **character accuracy** and whole-string **exact-match**. We train for
up to 30k steps (batch 64), evaluating every 200 steps on 640 held-out strings, and record
the first step at which a run reaches ≥99% character accuracy (`step_to_99`) as our
convergence metric. Runs are on a single A100 (bf16 autocast + TF32).

## Pipeline and unit tests

Before running any experiment I built a test suite (`tests/test_copy_pipeline.py`, 10
tests) around the three components my teammates' training code depends on: the
tokenizer/label-masking, the metrics, and the autoregressive generation/eval loop. Two
substantive bugs surfaced:

1. **Eval off-by-one.** The held-out evaluation set was constructed with an `np.arange`
   range that excluded the final valid length, so the reported accuracy was measured on
   a slightly different length distribution than training. The test pins the exact
   index range; fixing it removed a systematic bias in the eval numbers.
2. **LSTM weight-init bug.** The LSTM baseline shared/overwrote a weight tensor during
   initialization, which the generation test caught as a shape/val mismatch at decode
   time.

The suite also verifies the causal shift in `get_score` (predictions at position *t*
score token *t+1*), that character accuracy and exact-match agree on hand-constructed
cases, and that the context length is large enough to hold a full copy string. All 10
tests pass (13.6s). These tests gate every result below.

## 3-seed baseline

Trained the RoPE Transformer on the copy task with learning rate 5e-5 across 3 seeds.
**All three seeds reach 100% character accuracy and 100% exact-match**, converging to
≥99% at **600, 800, and 800 steps** (Figure 1). The near-identical convergence across
seeds shows the Transformer solves in-distribution copying reliably, not by lucky
initialization — consistent with the paper's claim that copying is easy for attention.

![3-seed convergence](figures/seed_variance.png)

*Figure 1. Steps to 99% character accuracy across 3 seeds. Low variance; all reach
perfect copy.*

## Learning-rate sweep

To match the tuning budget given to the Mamba baseline, I swept the Transformer learning
rate over 1e-5, 5e-5, 1e-4, 5e-4, 1e-3 (single seed). **Every learning rate reaches 100%
character accuracy**; only convergence speed differs (Figure 2). Speed improves sharply
from 1e-5 (3800 steps) to a plateau at 400 steps for 1e-4 and above. The most aggressive
rate (5e-4) converges fastest but shows a slight final instability (exact-match 0.997
vs. 1.000 elsewhere). The takeaway is that the Transformer result is **not** an artifact
of a single lucky learning rate: it solves the task across two orders of magnitude of
LR, so the comparison against Mamba is not biased by under-tuning the Transformer.

![LR sweep](figures/lr_sweep.png)

*Figure 2. Steps to 99% character accuracy vs. learning rate (log scale). All reach
perfect accuracy; 1e-4 and above converge fastest.*

## Prefix-vs-suffix lookup control

The copy task can in principle be solved by position (copy token *i* to position
*n+i*) rather than by content lookup. To probe this I ran the two *n*-gram retrieval
variants: **prefix** *n*-gram (query is the start of the target *n*-gram) and **suffix**
*n*-gram (query is the end), with lr 5e-5. The Transformer solves **both**: prefix reaches
perfect char accuracy and exact-match (99% at 1600 steps), suffix reaches 100% char
accuracy / 0.997 exact-match slightly faster (99% at 1000 steps) — see Figure 3. That the
model handles content-addressed lookup from either edge of the *n*-gram, not just
positional copying, indicates it is performing genuine associative retrieval, which is
exactly the capability the paper argues attention has and SSMs lack.

![Prefix vs suffix](figures/prefix_vs_suffix.png)

*Figure 3. Convergence on the prefix vs. suffix n-gram lookup control. Both solved.*

## Summary

Across 10 runs the RoPE Transformer solves copy and both *n*-gram lookup controls to
100% character accuracy, with low seed variance and robustness across a 100× learning-rate
range. This establishes a well-tuned, well-tested Transformer upper bound against which
the (separately reported) Mamba results are compared.
