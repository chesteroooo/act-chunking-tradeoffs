"""Confound check: are short-wait episodes simply easier to begin with?

Concern: for B, wait = 100 - trigger step. Short wait = late trigger = the arm approaches the cube late,
which may depend on the cube's initial position (e.g. the cube is farther away). If these episodes
also succeed more often *without* a perturbation, then the higher success rate with a short wait is
not necessarily because the policy looks at the scene again sooner.

Method: with the same seeds (episode i = seed 1000 + i), take the results of the unperturbed evaluation,
split episodes by their wait under the 4 cm perturbation, and compare the unperturbed success rates.
  - similar unperturbed success in both groups -> the effect of the wait is real
  - short-wait group is also clearly better without perturbation -> confounded

Usage:
    python check_wait_confound.py
"""
import json
import re

import numpy as np
from scipy.stats import fisher_exact

from stage_stats import find_max_rewards

EVAL = "/workspace/outputs/eval"
LOGS = "/workspace/outputs/perturb_logs"
SEED0 = 1000
# setting: (re-plan every n steps, unperturbed evaluation folder)
SETTINGS = {"n50": (50, "nsteps50ep_50"), "B": (100, "B_default"), "n25": (25, "nsteps50ep_25")}
DIST = "d04"


def success_list(folder):
    info = json.load(open(f"{EVAL}/{folder}/eval_info.json"))
    return [int(r) == 4 for r in find_max_rewards(info["per_task"])]


for name, (n, base_folder) in SETTINGS.items():
    try:
        base = success_list(base_folder)
    except FileNotFoundError:
        print(f"{name}: {base_folder} not found, skipped")
        continue
    print(f"\n=== {name} (unperturbed baseline: {base_folder}, {len(base)} episodes) ===")
    for mode in ["teleport", "drag"]:
        tag = f"ev_{mode}_{DIST}_{name}"
        pert = success_list(tag)
        rows = []
        for line in open(f"{LOGS}/{tag}.log"):
            m = re.search(r"seed=(\d+) step=(\d+) event=(teleport|drag)", line)
            if not m:
                continue
            i, t = int(m.group(1)) - SEED0, int(m.group(2))
            if 0 <= i < min(len(base), len(pert)):
                wait = ((t + n) // n) * n - t
                rows.append((wait, base[i], pert[i]))
        w = np.array([r[0] for r in rows])
        b = np.array([r[1] for r in rows])
        p = np.array([r[2] for r in rows])
        cut = np.median(w)
        s, l = w <= cut, w > cut
        pb = fisher_exact([[b[s].sum(), (~b[s]).sum()], [b[l].sum(), (~b[l]).sum()]])[1]
        pp = fisher_exact([[p[s].sum(), (~p[s]).sum()], [p[l].sum(), (~p[l]).sum()]])[1]
        print(f"  {mode:8s} (split at wait = {cut:.0f} steps)")
        print(f"    unperturbed: short wait {b[s].mean()*100:5.1f}% ({s.sum()}) | long wait {b[l].mean()*100:5.1f}% ({l.sum()})  p={pb:.3f}")
        print(f"    perturbed:   short wait {p[s].mean()*100:5.1f}% ({s.sum()}) | long wait {p[l].mean()*100:5.1f}% ({l.sum()})  p={pp:.3f}")
