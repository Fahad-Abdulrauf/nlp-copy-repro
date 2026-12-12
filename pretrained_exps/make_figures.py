"""Report figures and the claim table from results/fahad/all_summaries.csv.

  python3 pretrained_exps/collect_results.py
  python3 pretrained_exps/make_figures.py      # -> results/fahad/figures/

Error bars are the authors' statistic: std over the 3 batches (SQuAD: sem, one batch).
Points whose prompt plus answer do not fit in the 2048-token training context are drawn
hollow (phone book 160/200 entries, C4 800 tokens).
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTX = 2048

COLOR = {
    "pythia-410m": "#9ecae1", "pythia-1.4b": "#4292c6", "pythia-2.8b": "#08519c",
    "mamba-370m": "#fdae6b", "mamba-1.4b": "#f16913", "mamba-2.8b": "#a63603",
    "mamba2-130m": "#c7e9c0", "mamba2-370m": "#a1d99b", "mamba2-780m": "#74c476",
    "mamba2-1.3b": "#31a354", "mamba2-2.7b": "#006d2c",
    "transformerpp-2.7b": "#6a51a3", "mamba2attn-2.7b": "#e7298a",
}
MID = ["pythia-1.4b", "mamba-1.4b", "mamba2-1.3b"]
BIG = ["pythia-2.8b", "mamba-2.8b", "mamba2-2.7b", "transformerpp-2.7b", "mamba2attn-2.7b"]
FAMILIES = {
    "Pythia": ["pythia-410m", "pythia-1.4b", "pythia-2.8b"],
    "Mamba": ["mamba-370m", "mamba-1.4b", "mamba-2.8b"],
    "Mamba-2": ["mamba2-130m", "mamba2-370m", "mamba2-780m", "mamba2-1.3b", "mamba2-2.7b"],
}
VARIANTS = ["standard", "one_shot", "zero_shot", "sep_dash", "sep_is", "dashed_number",
            "instruction", "query_first"]


def load(path):
    data = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["exp"] == "smoke":
                continue
            key = (r["exp"], r["model"].split("/")[-1], r["variant"], r["metric"])
            data.setdefault(key, []).append(r)
    for rs in data.values():
        rs.sort(key=lambda r: float(r["length"]))
    return data


def over_ctx(exp, r):
    if exp == "c4_copy":
        return float(r["mean_prompt_tokens"]) + float(r["length"]) > CTX
    return float(r["over_context_frac"]) > 0


def curve(ax, data, exp, model, variant, metric, label=None, color=None, err=True, ls="-"):
    rs = data.get((exp, model, variant, metric))
    if not rs:
        return
    x = [float(r["length"]) for r in rs]
    y = [float(r["mean_over_batches"]) for r in rs]
    stat = "sem" if exp == "squad" else "std_over_batches"
    e = [float(r[stat]) for r in rs]
    c = color or COLOR.get(model)
    ax.plot(x, y, ls, color=c, label=label or model, lw=1.6)
    if err:
        ax.fill_between(x, [a - b for a, b in zip(y, e)], [a + b for a, b in zip(y, e)],
                        color=c, alpha=0.15, lw=0)
    for xi, yi, r in zip(x, y, rs):
        hollow = over_ctx(exp, r)
        ax.plot(xi, yi, "o", ms=4, color=c, mfc="white" if hollow else c)


def finish(ax, xlabel, ylabel, title, ylim=True):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if ylim:
        ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def save(fig, out, name):
    fig.tight_layout()
    path = os.path.join(out, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def fig_main(data, out, exp, metric, xlabel, name, variants=("standard",)):
    fig, axes = plt.subplots(len(variants), 2, figsize=(10, 3.6 * len(variants)), squeeze=False)
    for i, v in enumerate(variants):
        for j, (models, size) in enumerate([(MID, "~1.4B"), (BIG, "~2.8B")]):
            ax = axes[i][j]
            for m in models:
                curve(ax, data, exp, m, v, metric)
            finish(ax, xlabel, metric, f"{exp} ({v}), {size}")
    save(fig, out, name)


def fig_families(data, out, exp, metric, xlabel, name):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (fam, models) in zip(axes, FAMILIES.items()):
        for m in models:
            curve(ax, data, exp, m, "standard", metric)
        finish(ax, xlabel, metric, f"{exp}: {fam} by size")
    save(fig, out, name)


def fig_char_metrics(data, out):
    metrics = ["exact_match", "char_acc", "char_sim", "prefix_frac"]
    styles = ["-", "--", ":", "-."]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, exp, xl in [(axes[0], "c4_copy", "tokens to copy"), (axes[1], "phone_book", "entries")]:
        for m in MID:
            for met, ls in zip(metrics, styles):
                curve(ax, data, exp, m, "standard", met, label=f"{m} {met}", err=False, ls=ls)
        finish(ax, xl, "score", f"{exp}: exact match vs char metrics")
        ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out, "c_char_metrics.png")


def fig_variants(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    cmap = plt.get_cmap("tab10")
    for ax, m in zip(axes, MID):
        for k, v in enumerate(VARIANTS):
            metric = "digit_acc" if v == "dashed_number" else "exact_match"
            label = v + (" (digit_acc)" if v == "dashed_number" else "")
            curve(ax, data, "phone_book", m, v, metric, label=label, color=cmap(k), err=False)
        finish(ax, "entries", "exact match", f"phone book prompt variants: {m}")
    save(fig, out, "d_prompt_variants.png")


def fig_squad(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (models, size) in zip(axes, [(MID + ["pythia-410m", "mamba-370m"], "small/mid"), (BIG, "~2.8B")]):
        for m in models:
            curve(ax, data, "squad", m, "standard", "f1", err=False)
        finish(ax, "paragraph length (bucket)", "F1", f"SQuAD, {size}", ylim=False)
        ax.set_ylim(0, 0.8)
    save(fig, out, "squad_f1.png")


def value(data, exp, model, variant, metric, length):
    for r in data.get((exp, model, variant, metric), []):
        if float(r["length"]) == length:
            return float(r["mean_over_batches"])
    return None


def mean_over(data, exp, model, variant, metric, lo, hi):
    vals = [float(r["mean_over_batches"]) for r in data.get((exp, model, variant, metric), [])
            if lo <= float(r["length"]) <= hi]
    return sum(vals) / len(vals) if vals else None


def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def table(data, out):
    pb = lambda m, v="standard", L=100: value(data, "phone_book", m, v, "exact_match", L)
    c4 = lambda m, v="standard", L=300: value(data, "c4_copy", m, v, "exact_match", L)
    rows = []
    rows.append(["Phone book, 100 entries, exact match (Pythia vs Mamba, ~1.4B)",
                 f"pythia-1.4b {fmt(pb('pythia-1.4b'))}, mamba-1.4b {fmt(pb('mamba-1.4b'))}"])
    rows.append(["Phone book, 100 entries: smallest Pythia vs biggest Mamba",
                 f"pythia-410m {fmt(pb('pythia-410m'))}, mamba-2.8b {fmt(pb('mamba-2.8b'))}"])
    rows.append(["Phone book, 100 entries, ~2.8B",
                 ", ".join(f"{m} {fmt(pb(m))}" for m in BIG)])
    rows.append(["C4 copy, 300 tokens, exact match, ~1.4B",
                 ", ".join(f"{m} {fmt(c4(m))}" for m in MID)])
    rows.append(["C4 copy, 300 tokens, exact match, ~2.8B",
                 ", ".join(f"{m} {fmt(c4(m))}" for m in BIG)])
    rows.append(["Shuffled C4 (token shuffle), 200 tokens, ~1.4B: standard -> random",
                 ", ".join(f"{m} {fmt(c4(m, 'standard', 200))} -> {fmt(c4(m, 'random', 200))}" for m in MID)])
    rows.append(["Shuffled C4 (word shuffle), 200 tokens, ~1.4B",
                 ", ".join(f"{m} {fmt(c4(m, 'shuffled_words', 200))}" for m in MID)])
    for m in ["pythia-2.8b", "mamba-2.8b", "mamba2-2.7b", "transformerpp-2.7b", "mamba2attn-2.7b"]:
        a = mean_over(data, "squad", m, "standard", "f1", 40, 120)
        b = mean_over(data, "squad", m, "standard", "f1", 340, 420)
        rows.append([f"SQuAD F1, short (40-120) -> long (340-420) paragraphs: {m}", f"{fmt(a)} -> {fmt(b)}"])
    for m in MID:
        vals = {v: pb(m, v) for v in VARIANTS if v != "dashed_number"}
        lo, hi = min(vals, key=lambda k: vals[k] or 0), max(vals, key=lambda k: vals[k] or 0)
        rows.append([f"Prompt variants, 100 entries, {m}: worst / best",
                     f"{lo} {fmt(vals[lo])} / {hi} {fmt(vals[hi])}"])
    for m in MID:
        rows.append([f"C4 300 tokens, {m}: exact match / char_acc / char_sim / prefix_frac",
                     " / ".join(fmt(value(data, "c4_copy", m, "standard", k, 300))
                                for k in ["exact_match", "char_acc", "char_sim", "prefix_frac"])])
    path = os.path.join(out, "claim_numbers.md")
    with open(path, "w") as f:
        f.write("| Measurement | Ours |\n|---|---|\n")
        for a, b in rows:
            f.write(f"| {a} | {b} |\n")
    print(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(REPO, "results", "fahad", "all_summaries.csv"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "fahad", "figures"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load(a.csv)
    fig_main(data, a.out, "phone_book", "exact_match", "phone-book entries", "phonebook.png")
    fig_main(data, a.out, "c4_copy", "exact_match", "tokens to copy", "c4_copy.png",
             variants=("standard", "random"))
    fig_families(data, a.out, "phone_book", "exact_match", "phone-book entries", "phonebook_by_size.png")
    fig_families(data, a.out, "c4_copy", "exact_match", "tokens to copy", "c4_copy_by_size.png")
    fig_squad(data, a.out)
    fig_char_metrics(data, a.out)
    fig_variants(data, a.out)
    table(data, a.out)


if __name__ == "__main__":
    main()
