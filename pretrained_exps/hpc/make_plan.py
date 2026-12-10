"""Writes the eval plan for the job array: one line per array task, several configs per line.
Groups are per model so the model is loaded once; big models get their C4 runs on a
separate line so no task runs much past ~6 h.

  python3 pretrained_exps/hpc/make_plan.py main hybrid variants > plan.txt
"""
import sys

PB = "20 40 60 80 100 120 140 160 200"
C4 = "25 50 100 200 300 400 500 600 800"
SMALL = ["EleutherAI/pythia-410m", "EleutherAI/pythia-1.4b", "state-spaces/mamba-370m",
         "state-spaces/mamba-1.4b", "state-spaces/mamba2-130m", "state-spaces/mamba2-370m",
         "state-spaces/mamba2-780m", "state-spaces/mamba2-1.3b"]
BIG = ["EleutherAI/pythia-2.8b", "state-spaces/mamba-2.8b", "state-spaces/mamba2-2.7b"]
HYBRID = ["state-spaces/transformerpp-2.7b", "state-spaces/mamba2attn-2.7b"]
TRIO = ["EleutherAI/pythia-1.4b", "state-spaces/mamba-1.4b", "state-spaces/mamba2-1.3b"]
PB_VARIANTS = ["one_shot", "zero_shot", "sep_dash", "sep_is", "dashed_number", "instruction", "query_first"]


def cfg(model, task, variant, lengths=None):
    s = f"--model {model} --task {task} --variant {variant} --quiet"
    return s + (f" --lengths {lengths}" if lengths else "")


def main_lines(models, big):
    out = []
    for m in models:
        lookup = [cfg(m, "phone_book", "standard", PB), cfg(m, "squad", "standard")]
        copy = [cfg(m, "c4_copy", "standard", C4), cfg(m, "c4_copy", "random", C4)]
        if big:
            out += [lookup, copy]
        else:
            out.append(lookup + copy)
    return out


groups = sys.argv[1:] or ["main"]
lines = []
for g in groups:
    if g == "main":
        lines += main_lines(SMALL, big=False) + main_lines(BIG, big=True)
    elif g == "hybrid":
        lines += main_lines(HYBRID, big=True)
    elif g == "variants":
        for m in TRIO:
            lines.append([cfg(m, "phone_book", v, PB) for v in PB_VARIANTS] + [cfg(m, "c4_copy", "shuffled_words", C4)])
    else:
        sys.exit(f"unknown group {g}")
for ln in lines:
    print(" ;; ".join(ln))
