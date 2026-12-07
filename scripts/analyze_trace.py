"""Analyze trace-mode logs: after the finger comes within a given distance of the cube,
how long until it actually touches the cube?

Usage:
    python analyze_trace.py /workspace/outputs/perturb_logs/trace_n50.log [more logs ...]

Each log line looks like:
    seed=1003 contact=152 d25cm=88 d20cm=101 d15cm=115 d10cm=130 d8cm=136 d5cm=144
meaning: first contact with the cube at step 152; the finger first came within 25 cm at step 88, ...
"Reaction time" = contact step - step of entering that distance, in seconds (0.02 s per step).
"""
import re
import sys

import numpy as np

DT = 0.02

for path in sys.argv[1:]:
    budgets = {}
    n = 0
    for line in open(path):
        m = re.search(r"contact=(\d+)", line)
        if not m:
            continue
        n += 1
        contact = int(m.group(1))
        for th, step in re.findall(r"d(\d+)cm=(-?\d+)", line):
            step = int(step)
            if step >= 0:
                budgets.setdefault(int(th), []).append((contact - step) * DT)

    print(f"{path} ({n} episodes reached the cube)")
    print("  trigger dist   time from entering that distance to contact (s)")
    for th in sorted(budgets, reverse=True):
        b = np.array(budgets[th])
        print(f"  {th:3d} cm   mean {b.mean():.2f}  median {np.median(b):.2f}  "
              f"min {b.min():.2f}  max {b.max():.2f}  ({len(b)} episodes)")
    print()
