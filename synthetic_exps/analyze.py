"""Plots and the summary table for the Mamba state-size sweep and the LSTM runs.

    python3 synthetic_exps/analyze.py --runs_dir "$SYN_ROOT/runs" --out_dir "$SYN_ROOT/figures"

Smoke runs (a directory named ``smoke``) are skipped unless ``--include_smoke``.
"""
import argparse
import csv
import json
import os

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt


CHANCE = 1.0 / 26.0
STATE_ORDER = [16, 32, 64, 128, 256]


def discover(root, include_smoke):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        if "config.json" not in files and "status.json" not in files:
            continue
        if not include_smoke and f"{os.sep}smoke{os.sep}" in dirpath + os.sep:
            continue
        found.append(dirpath)
    return sorted(found)


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_run(path):
    config = _read_json(os.path.join(path, "config.json")) or {}
    status = _read_json(os.path.join(path, "status.json")) or {}
    done = _read_json(os.path.join(path, "DONE"))
    args = config.get("args") or {}
    eval_rows = _read_jsonl(os.path.join(path, "eval_log.jsonl"))
    train_rows = _read_jsonl(os.path.join(path, "train_log.jsonl"))
    # Headline length is max_train_len. Shorter final-eval rows stay in the log only.
    target = args.get("max_train_len")
    eval_rows = [r for r in eval_rows if target is None or r.get("length") == target]
    return {
        "path": path,
        "model": args.get("model") or status.get("model"),
        "state_dim": args.get("state_dim"),
        "seed": args.get("seed"),
        "n_params": config.get("n_params") or status.get("n_params"),
        "finished": done is not None or bool(status.get("finished")),
        "failed": os.path.exists(os.path.join(path, "FAILED")),
        "step": (done or status).get("step"),
        "total_steps": config.get("total_steps") or status.get("total_steps"),
        "examples": (done or status).get("examples"),
        "book": done or status,
        "eval": eval_rows,
        "train": train_rows,
        "tag": args.get("tag"),
    }


def _last(rows, mode, key):
    picked = [r for r in rows if r.get("mode") == mode]
    if not picked:
        return None
    return picked[-1].get(key)


def _crossing(run, mode):
    """First logged eval at max_train_len whose character accuracy reaches 99%."""
    for row in run["eval"]:
        if row.get("mode") != mode:
            continue
        char = row.get("char_mean")
        if char is not None and char >= 0.99:
            return True, row.get("examples")
    book = run["book"] or {}
    suffix = "tf" if mode == "teacher_forced" else "ar"
    if book.get(f"reached_99_{suffix}"):
        return True, book.get(f"examples_to_99_{suffix}")
    return False, None


def summary_row(run):
    book = run["book"] or {}
    hit_tf, ex_tf = _crossing(run, "teacher_forced")
    hit_ar, ex_ar = _crossing(run, "greedy")
    return {
        "tag": run["tag"],
        "model": run["model"],
        "state_dim": run["state_dim"] if run["model"] == "mamba" else "",
        "seed": run["seed"],
        "finished": run["finished"],
        "failed": run["failed"],
        "n_params": run["n_params"],
        "step": run["step"],
        "total_steps": run["total_steps"],
        "examples": run["examples"],
        "final_loss": run["train"][-1]["loss"] if run["train"] else None,
        "final_char_tf": _last(run["eval"], "teacher_forced", "char_mean"),
        "final_exact_tf": _last(run["eval"], "teacher_forced", "exact_mean"),
        "final_char_ar": _last(run["eval"], "greedy", "char_mean"),
        "final_exact_ar": _last(run["eval"], "greedy", "exact_mean"),
        "reached_99_tf": hit_tf,
        "examples_to_99_tf": ex_tf,
        "reached_99_ar": hit_ar,
        "examples_to_99_ar": ex_ar,
        "best_char_tf": book.get("best_char_tf"),
        "best_char_ar": book.get("best_char_ar"),
    }


def _interp(runs, mode, ykey, grid):
    curves = []
    for run in runs:
        rows = [r for r in run["eval"] if r.get("mode") == mode and r.get("examples") is not None]
        if len(rows) < 2:
            continue
        xs = np.array([r["examples"] for r in rows], dtype=np.float64)
        ys = np.array([r[ykey] for r in rows], dtype=np.float64)
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        # np.interp needs increasing x. Drop duplicate example counts.
        keep = np.concatenate([[True], np.diff(xs) > 0])
        xs, ys = xs[keep], ys[keep]
        if len(xs) < 2:
            continue
        curves.append(np.interp(grid, xs, ys, left=np.nan, right=np.nan))
    if not curves:
        return None, None
    stacked = np.vstack(curves)
    return np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0)


def _grid_from(runs, mode):
    xs = []
    for run in runs:
        for row in run["eval"]:
            if row.get("mode") == mode and row.get("examples") is not None:
                xs.append(row["examples"])
    if not xs:
        return None
    return np.linspace(min(xs), max(xs), 200)


def _label(run):
    if run["model"] == "mamba":
        return f"Mamba S={run['state_dim']}"
    return "LSTM"


def plot_learning_curves(runs, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=False)
    specs = [("teacher_forced", "char_mean", "Teacher-forced character accuracy"),
             ("greedy", "char_mean", "Greedy character accuracy")]
    mamba_groups = {}
    lstm = [r for r in runs if r["model"] == "lstm"]
    for run in runs:
        if run["model"] == "mamba":
            mamba_groups.setdefault(run["state_dim"], []).append(run)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(STATE_ORDER)))
    color_of = {s: colors[i] for i, s in enumerate(STATE_ORDER)}
    for ax, (mode, ykey, title) in zip(axes, specs):
        for state, group in sorted(mamba_groups.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
            grid = _grid_from(group, mode)
            if grid is None:
                continue
            mean, std = _interp(group, mode, ykey, grid)
            if mean is None:
                continue
            ax.plot(grid, mean, color=color_of.get(state, "C0"), label=f"Mamba S={state}")
            ax.fill_between(grid, mean - std, mean + std, color=color_of.get(state, "C0"), alpha=0.15)
        grid = _grid_from(lstm, mode)
        if grid is not None:
            mean, std = _interp(lstm, mode, ykey, grid)
            if mean is not None:
                ax.plot(grid, mean, color="black", linestyle="--", label="LSTM")
                ax.fill_between(grid, mean - std, mean + std, color="black", alpha=0.12)
        ax.axhline(CHANCE, color="0.5", linewidth=0.8, label="uniform chance")
        ax.axhline(0.99, color="0.2", linewidth=0.8, linestyle=":")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("training examples (complete strings)")
        ax.set_ylabel("character accuracy")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "learning_curves_char.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "learning_curves_char.pdf"))
    plt.close(fig)

    # Loss curves, one line per seed, colored by configuration.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for run in runs:
        rows = run["train"]
        if len(rows) < 2:
            continue
        step = max(1, len(rows) // 2000)
        rows = rows[::step]
        xs = [r["examples"] for r in rows]
        ys = [r["loss"] for r in rows]
        color = color_of.get(run["state_dim"], "black") if run["model"] == "mamba" else "black"
        style = "-" if run["model"] == "mamba" else "--"
        ax.plot(xs, ys, color=color, linestyle=style, alpha=0.85, linewidth=1.0)
    ax.set_xlabel("training examples (complete strings)")
    ax.set_ylabel("masked next-token loss")
    ax.set_title("Training loss by seed")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "loss_curves.pdf"))
    plt.close(fig)


def plot_state_size(rows, out_dir):
    mamba = [r for r in rows if r["model"] == "mamba" and r["final_char_ar"] is not None or (r["model"] == "mamba" and r["final_char_tf"] is not None)]
    if not mamba:
        return
    states = [s for s in STATE_ORDER if any(r["state_dim"] == s for r in mamba)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in (
        (axes[0], "final_char_ar", "Final greedy character accuracy"),
        (axes[1], "final_exact_ar", "Final greedy exact match"),
    ):
        means, stds, xs = [], [], []
        for state in states:
            vals = [r[key] for r in mamba if r["state_dim"] == state and r[key] is not None]
            if not vals:
                continue
            xs.append(str(state))
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
        ax.bar(xs, means, yerr=stds, color=plt.cm.viridis(np.linspace(0.15, 0.85, len(xs))), capsize=4)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Mamba state size")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mamba_state_size.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "mamba_state_size.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for state in states:
        vals = [r["examples_to_99_ar"] for r in mamba if r["state_dim"] == state and r["reached_99_ar"]]
        missing = sum(1 for r in mamba if r["state_dim"] == state and not r["reached_99_ar"])
        if vals:
            ax.scatter([str(state)] * len(vals), vals, label=f"S={state} reached")
        if missing:
            ax.scatter([str(state)], [0], marker="x", color="0.3")
    ax.set_ylabel("examples to 99% greedy character accuracy")
    ax.set_xlabel("Mamba state size")
    ax.set_title("Examples to 99% (x at 0 = a seed that did not reach it)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "examples_to_99.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "examples_to_99.pdf"))
    plt.close(fig)


def plot_exact_vs_char(rows, out_dir):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for row in rows:
        if row["final_char_ar"] is None or row["final_exact_ar"] is None:
            continue
        marker = "o" if row["model"] == "mamba" else "s"
        ax.scatter(row["final_char_ar"], row["final_exact_ar"], marker=marker)
        ax.annotate(
            f"{row['model'][0].upper()}{row['state_dim'] or ''}/s{row['seed']}",
            (row["final_char_ar"], row["final_exact_ar"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("greedy character accuracy")
    ax.set_ylabel("greedy exact match")
    ax.set_title("Exact match vs character accuracy")
    ax.plot([0, 1], [0, 1], color="0.8", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exact_vs_char.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "exact_vs_char.pdf"))
    plt.close(fig)


def plot_seeds(runs, out_dir):
    groups = {}
    for run in runs:
        key = ("mamba", run["state_dim"]) if run["model"] == "mamba" else ("lstm", None)
        groups.setdefault(key, []).append(run)
    keys = sorted(groups, key=lambda k: (k[0] != "mamba", k[1] or 0))
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4), sharey=True, squeeze=False)
    for ax, key in zip(axes[0], keys):
        for run in groups[key]:
            rows = [r for r in run["eval"] if r.get("mode") == "greedy"]
            if not rows:
                rows = [r for r in run["eval"] if r.get("mode") == "teacher_forced"]
            if not rows:
                continue
            ax.plot([r["examples"] for r in rows], [r["char_mean"] for r in rows], label=f"seed {run['seed']}")
        ax.set_title("LSTM" if key[0] == "lstm" else f"Mamba S={key[1]}")
        ax.set_xlabel("examples")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("character accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "seeds.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "seeds.pdf"))
    plt.close(fig)


def _fmt(value, pct=False):
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if pct:
        return f"{100 * float(value):.2f}%"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def write_report(rows, out_dir):
    fields = list(rows[0].keys()) if rows else []
    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Sweep results",
        "",
        "Greedy character accuracy is the headline 99% metric (Appendix A says greedy decoding).",
        "Teacher-forced numbers are the score implemented in `test_utils.get_score`.",
        "A blank `examples_to_99_*` cell means that seed did not reach 99% on the logged evals.",
        "",
        "| model | state | seed | done | examples | char TF | exact TF | char greedy | exact greedy | ex. to 99% greedy | final char if short |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        short = "" if row["reached_99_ar"] else _fmt(row["final_char_ar"], pct=True)
        lines.append(
            "| {model} | {state} | {seed} | {done} | {ex} | {ctf} | {etf} | {car} | {ear} | {to99} | {short} |".format(
                model=row["model"],
                state=row["state_dim"],
                seed=row["seed"],
                done="yes" if row["finished"] else "no",
                ex=row["examples"] if row["examples"] is not None else "",
                ctf=_fmt(row["final_char_tf"], pct=True),
                etf=_fmt(row["final_exact_tf"], pct=True),
                car=_fmt(row["final_char_ar"], pct=True),
                ear=_fmt(row["final_exact_ar"], pct=True),
                to99=row["examples_to_99_ar"] if row["reached_99_ar"] else "",
                short=short,
            )
        )
    lines += ["", "## Reading the state-size sweep", ""]
    by_state = {}
    for row in rows:
        if row["model"] != "mamba" or row["final_char_ar"] is None:
            continue
        by_state.setdefault(row["state_dim"], []).append(row["final_char_ar"])
    if by_state:
        ranking = sorted(by_state, key=lambda s: float(np.mean(by_state[s])), reverse=True)
        pretty = ", ".join(f"S={s} ({100 * float(np.mean(by_state[s])):.2f}%)" for s in ranking)
        lines.append(f"Mean final greedy character accuracy, high to low: {pretty}.")
        lines.append(
            "Appendix A says the best state size in the authors' sweep was 32. "
            "Compare that ranking with the one above before calling the sweep reproduced."
        )
    else:
        lines.append("No finished greedy evals yet.")
    lstm = [r["final_char_ar"] for r in rows if r["model"] == "lstm" and r["final_char_ar"] is not None]
    if lstm:
        lines.append(
            f"LSTM mean final greedy character accuracy: {100 * float(np.mean(lstm)):.2f}% "
            f"over {len(lstm)} seed(s)."
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "RESULTS.md"), "w") as f:
        f.write(text)
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default=os.environ.get("SYN_ROOT", "results/synthetic_copy") )
    p.add_argument("--out_dir", default=None)
    p.add_argument("--include_smoke", action="store_true")
    args = p.parse_args()
    runs_dir = args.runs_dir
    if os.path.isdir(os.path.join(runs_dir, "runs")) and not os.path.exists(os.path.join(runs_dir, "config.json")):
        # SYN_ROOT itself, not the runs child. Walk from SYN_ROOT either way.
        pass
    out_dir = args.out_dir or os.path.join(runs_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    paths = discover(runs_dir, args.include_smoke)
    if not paths:
        raise SystemExit(f"no runs under {runs_dir}")
    runs = [load_run(path) for path in paths]
    rows = [summary_row(run) for run in runs]
    plot_learning_curves(runs, out_dir)
    plot_state_size(rows, out_dir)
    plot_exact_vs_char(rows, out_dir)
    plot_seeds(runs, out_dir)
    text = write_report(rows, out_dir)
    print(text)
    print(f"wrote figures and summary to {out_dir}")


if __name__ == "__main__":
    main()
