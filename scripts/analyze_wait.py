"""After a perturbation, how long until the policy looks at the scene again?
Do episodes with a longer wait fail more often?

With n_action_steps = n, the policy re-plans at steps 0, n, 2n, ...
The perturbation happens at step t (step= in the log); the action at that step was decided before
the perturbation, so the policy first "sees" the new cube position at the first multiple of n after t.
Wait (steps) = that step - t.

Data used:
  - outputs/perturb_logs/ev_<mode>_<dist>_<setting>.log  (perturbation step, episode identified by seed)
  - outputs/eval/ev_<mode>_<dist>_<setting>/eval_info.json  (max reward of each episode)
Assumption: episode i of a LeRobot evaluation uses seed 1000 + i (consistent with the seeds in the logs).

Usage:
    python analyze_wait.py                 # main experiment, trigger distance 15 cm (ev_...)
    PREFIX=ev10 python analyze_wait.py     # sensitivity check, trigger distance 10 cm (ev10_...)
"""
import json
import os
import re

import numpy as np

from stage_stats import find_max_rewards

EVAL = "/workspace/outputs/eval"
LOGS = "/workspace/outputs/perturb_logs"
SEED0 = 1000
PREFIX = os.environ.get("PREFIX", "ev")
SETTINGS = {"n25": 25, "n50": 50, "B": 100}
MODES = ["teleport", "drag"]
DISTS = ["d02", "d04", "d08"]


def load(tag, n):
    info = json.load(open(f"{EVAL}/{tag}/eval_info.json"))
    success = [int(r) == 4 for r in find_max_rewards(info["per_task"])]
    rows = []
    for line in open(f"{LOGS}/{tag}.log"):
        m = re.search(r"seed=(\d+) step=(\d+) event=(teleport|drag)", line)
        if not m:
            continue
        i = int(m.group(1)) - SEED0
        t = int(m.group(2))
        if not 0 <= i < len(success):
            continue
        next_replan = ((t + 1 + n - 1) // n) * n  # first multiple of n after t
        rows.append((t, next_replan - t, success[i]))
    return rows


print(f"=== 1. Step at which the perturbation happens ({PREFIX}) ===")
for name, n in SETTINGS.items():
    steps = []
    for mode in MODES:
        for d in DISTS:
            try:
                steps += [t for t, _, _ in load(f"{PREFIX}_{mode}_{d}_{name}", n)]
            except FileNotFoundError:
                pass
    s = np.array(steps)
    print(f"  {name:4s} (re-plans every {n:3d} steps): mean step {s.mean():5.1f}, "
          f"median {np.median(s):5.1f}, range {s.min()}-{s.max()} ({len(s)} perturbations)")

print("\n=== 2. Wait vs. success rate (per setting, both perturbation modes pooled; per distance) ===")
for d in DISTS:
    print(f"\n  distance {d[1:]} cm")
    for name, n in SETTINGS.items():
        rows = []
        for mode in MODES:
            try:
                rows += load(f"{PREFIX}_{mode}_{d}_{name}", n)
            except FileNotFoundError:
                pass
        if not rows:
            continue
        waits = np.array([w for _, w, _ in rows])
        succ = np.array([s for _, _, s in rows])
        cut = np.median(waits)
        short = succ[waits <= cut]
        long_ = succ[waits > cut]
        print(f"    {name:4s}: mean wait {waits.mean():5.1f} steps ({waits.mean() * 0.02:.2f} s) | "
              f"wait <= {cut:.0f}: success {short.mean() * 100:5.1f}% ({len(short)} episodes) | "
              f"wait > {cut:.0f}: success {long_.mean() * 100 if len(long_) else float('nan'):5.1f}% ({len(long_)} episodes)")
