"""Merge every results/fahad/<exp>/<run>/summary.csv into one CSV, and optionally plot.

  python3 pretrained_exps/collect_results.py                       # -> results/fahad/all_summaries.csv
  python3 pretrained_exps/collect_results.py --plot --exp phone_book --metric exact_match
  python3 pretrained_exps/collect_results.py --plot --exp phone_book --metric char_sim \
      --variant standard --models pythia-1.4b mamba-1.4b mamba2-1.3b
"""
import argparse
import csv
import glob
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", default=os.path.join(REPO, "results", "fahad"))
    p.add_argument("--plot", action="store_true")
    p.add_argument("--exp", help="experiment folder to plot, e.g. phone_book")
    p.add_argument("--metric", default="exact_match")
    p.add_argument("--variant", help="only this prompt variant (default: all, one line per model+variant)")
    p.add_argument("--models", nargs="*", help="short model names to include")
    a = p.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(a.results_root, "*", "*", "summary.csv"))):
        exp = os.path.basename(os.path.dirname(os.path.dirname(path)))
        run = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append({"exp": exp, "run": run, **r})
    out = os.path.join(a.results_root, "all_summaries.csv")
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} rows from {len({(r['exp'], r['run']) for r in rows})} runs -> {out}")

    if not a.plot:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = [r for r in rows if r["metric"] == a.metric and (not a.exp or r["exp"] == a.exp)
           and (not a.variant or r["variant"] == a.variant)
           and (not a.models or r["model"].split("/")[-1] in a.models)]
    lines = {}
    for r in sel:
        lines.setdefault((r["model"].split("/")[-1], r["variant"]), []).append(r)
    fig, ax = plt.subplots(figsize=(6, 4))
    for (model, variant), rs in sorted(lines.items()):
        rs.sort(key=lambda r: float(r["length"]))
        x = [float(r["length"]) for r in rs]
        y = [float(r["mean_over_batches"]) for r in rs]
        e = [float(r["std_over_batches"]) for r in rs]
        label = model if a.variant else f"{model} ({variant})"
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=label)
    ax.set_xlabel("phone-book entries" if a.exp == "phone_book" else "length")
    ax.set_ylabel(a.metric)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    ax.set_title(f"{a.exp or 'all'}: {a.metric}")
    fig.tight_layout()
    png = os.path.join(a.results_root, f"plot_{a.exp or 'all'}_{a.metric}{'_' + a.variant if a.variant else ''}.png")
    fig.savefig(png, dpi=150)
    print(f"plot -> {png}")


if __name__ == "__main__":
    main()
