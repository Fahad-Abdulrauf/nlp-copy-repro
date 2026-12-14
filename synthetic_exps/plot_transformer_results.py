#!/usr/bin/env python3
"""Generate the Transformer copy-task figures for the final report.

Numbers are the step at which each run first reached >=99% character accuracy
(step_to_99), pulled from each run's status.json. All runs reached perfect
character accuracy (1.0) and near-perfect exact-match; convergence speed is the
differentiating metric, so that is what we plot.

Source runs: $SCRATCH/nlp-copy/synthetic_copy/runs/transformer/
Model: GPT-NeoX w/ RoPE, 12 layers, hidden 1024, 16 heads. Task: copy
(char vocab 26 + 4 specials), max_train_len 300, batch 64.

Run:  python synthetic_exps/plot_transformer_results.py
Out:  synthetic_exps/figures/{seed_variance,lr_sweep,prefix_vs_suffix}.png
"""
import os
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})
BLUE, ORANGE, GREEN = "#2b6cb0", "#dd6b20", "#2f855a"

# --- 3-seed baseline (lr 5e-5) -------------------------------------------
seeds = [1, 2, 3]
seed_step99 = [600, 800, 800]          # step_to_99
seed_exact = [1.0000, 1.0000, 1.0000]  # final exact-match

fig, ax = plt.subplots(figsize=(5, 3.6))
ax.bar([str(s) for s in seeds], seed_step99, color=BLUE, width=0.6)
for s, v in zip(range(len(seeds)), seed_step99):
    ax.text(s, v + 20, str(v), ha="center", va="bottom", fontsize=10)
ax.set_xlabel("random seed")
ax.set_ylabel("steps to 99% char accuracy")
ax.set_title("Transformer copy: 3-seed convergence (lr = 5e-5)")
ax.set_ylim(0, max(seed_step99) * 1.25)
fig.text(0.5, -0.04,
         "All three seeds reach 100% char accuracy and 100% exact-match.",
         ha="center", fontsize=9, style="italic")
fig.savefig(os.path.join(OUT, "seed_variance.png"))
plt.close(fig)

# --- LR sweep ------------------------------------------------------------
lrs = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
lr_step99 = [3800, 800, 400, 400, 400]
lr_exact = [1.0000, 1.0000, 1.0000, 0.9969, 1.0000]

fig, ax = plt.subplots(figsize=(5.4, 3.8))
ax.plot(lrs, lr_step99, "o-", color=BLUE, lw=2, ms=7)
for x, y in zip(lrs, lr_step99):
    ax.annotate(str(y), (x, y), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("learning rate")
ax.set_ylabel("steps to 99% char accuracy")
ax.set_title("Transformer copy: learning-rate sweep")
ax.set_ylim(0, max(lr_step99) * 1.18)
ax.grid(axis="y", ls=":", alpha=0.5)
fig.text(0.5, -0.04,
         "Every LR reaches 100% char accuracy; only convergence speed varies "
         "(5e-4 final exact-match 0.997).",
         ha="center", fontsize=8.5, style="italic")
fig.savefig(os.path.join(OUT, "lr_sweep.png"))
plt.close(fig)

# --- Prefix vs suffix control -------------------------------------------
tasks = ["prefix n-gram", "suffix n-gram"]
pvs_step99 = [1600, 1000]
pvs_exact = [1.0000, 0.9969]

fig, ax = plt.subplots(figsize=(4.8, 3.6))
ax.bar(tasks, pvs_step99, color=[ORANGE, GREEN], width=0.55)
for i, v in zip(range(len(tasks)), pvs_step99):
    ax.text(i, v + 25, str(v), ha="center", va="bottom", fontsize=10)
ax.set_ylabel("steps to 99% char accuracy")
ax.set_title("Prefix vs. suffix lookup control (lr = 5e-5)")
ax.set_ylim(0, max(pvs_step99) * 1.25)
fig.text(0.5, -0.04,
         "Both solved: prefix exact-match 1.000, suffix 0.997.",
         ha="center", fontsize=9, style="italic")
fig.savefig(os.path.join(OUT, "prefix_vs_suffix.png"))
plt.close(fig)

print("wrote:")
for f in ("seed_variance.png", "lr_sweep.png", "prefix_vs_suffix.png"):
    print("  " + os.path.join(OUT, f))
