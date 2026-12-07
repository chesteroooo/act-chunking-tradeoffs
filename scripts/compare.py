"""Fisher's exact test: n=50 vs. the other settings (no perturbation, 50 episodes each)."""
from scipy.stats import fisher_exact

# (successful episodes, total episodes)
results = {
    "n=25": (33, 50),
    "n=50": (41, 50),
    "n=75": (36, 50),
    "n=100 (B)": (31, 50),
    "D ensembling": (38, 50),
}

base = "n=50"
s1, t1 = results[base]
for name, (s2, t2) in results.items():
    if name == base:
        continue
    table = [[s1, t1 - s1], [s2, t2 - s2]]
    _, p = fisher_exact(table)
    print(f"{base} vs {name}: p = {p:.3f}")
