#!/bin/bash
# Print step / examples / 99% flags for every run under $SYN_ROOT.
set -euo pipefail
source "$(dirname "$0")/config.sh"
python3 - "$SYN_ROOT/runs" <<'PY'
import json, os, sys
root = sys.argv[1]
rows = []
for dirpath, dirs, files in os.walk(root):
    if "status.json" not in files and "DONE" not in files:
        continue
    path = os.path.join(dirpath, "DONE" if "DONE" in files else "status.json")
    with open(path) as f:
        d = json.load(f)
    name = os.path.relpath(dirpath, root)
    step = d.get("step")
    total = d.get("total_steps")
    done = "DONE" if "DONE" in files else ("FAILED" if "FAILED" in files else "run")
    def yn(k):
        v = d.get(k)
        return "yes" if v else "no"
    rows.append((name, done, step, total, d.get("examples"), yn("reached_99_ar"), yn("reached_99_tf")))
for name, done, step, total, examples, ar, tf in sorted(rows):
    print(f"{done:6} {step}/{total}  examples={examples}  99%greedy={ar}  99%tf={tf}  {name}")
if not rows:
    print(f"no runs in {root}")
PY
