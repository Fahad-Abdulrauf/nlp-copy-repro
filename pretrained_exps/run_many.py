"""Run several run_eval.py configs in one process, so each model is loaded once.

  python3 pretrained_exps/run_many.py --plan plan.txt --line 3

Each plan line holds run_eval.py argument strings separated by ' ;; '.
Configs that already finished (COMPLETE marker) are skipped.
"""
import argparse
import os
import shlex
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--plan", required=True)
p.add_argument("--line", type=int, required=True, help="0-based line index (SLURM_ARRAY_TASK_ID)")
a = p.parse_args()

with open(a.plan) as f:
    lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
configs = [c.strip() for c in lines[a.line].split(";;") if c.strip()]
failed = []
for c in configs:
    t0 = time.time()
    print(f"\n#### {c}", flush=True)
    try:
        run_eval.main(shlex.split(c))
    except Exception as e:  # keep going so one bad config doesn't waste the GPU slot
        print(f"FAILED: {c}: {e!r}", flush=True)
        failed.append(c)
    print(f"#### {time.time() - t0:.0f}s", flush=True)
if failed:
    print(f"{len(failed)} config(s) failed", flush=True)
    sys.exit(1)
