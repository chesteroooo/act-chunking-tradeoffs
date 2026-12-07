"""Generate the three figures in figures/ from the eval_info.json files in /workspace/outputs/eval."""
import json

import matplotlib
matplotlib.use("Agg")  # headless: write image files only
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from stage_stats import find_max_rewards

EVAL = "/workspace/outputs/eval"
FIG = "/workspace/act-project/figures"


def load(folder):
    info = json.load(open(f"{EVAL}/{folder}/eval_info.json"))
    o = info["overall"]
    r = [int(x) for x in find_max_rewards(info["per_task"])]
    return {
        "rate": o["pc_success"],
        "ci": o["pc_success_ci95"],
        "stuck": r.count(0),
        "mid": r.count(1) + r.count(2) + r.count(3),
        "success": r.count(4),
        "n": len(r),
    }


# ---------- Figure 1: trade-off in the number of executed steps (50 episodes each) ----------
runs = {
    1: "nsteps50ep_1",
    2: "nsteps50ep_2",
    5: "nsteps50ep_5",
    10: "nsteps50ep_10",
    25: "nsteps50ep_25",
    50: "nsteps50ep_50",
    75: "nsteps50ep_75",
    100: "B_default",
}
xs = list(runs)
data = [load(f) for f in runs.values()]
assert all(d["n"] == 50 for d in data), [(x, d["n"]) for x, d in zip(xs, data)]

rates = [d["rate"] for d in data]
err = [[d["rate"] - d["ci"][0] for d in data], [d["ci"][1] - d["rate"] for d in data]]
ticks = xs  # log scale so that 1, 2 and 5 do not overlap

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))

# Left: success rate
ax[0].errorbar(xs, rates, yerr=err, marker="o", capsize=4, color="tab:blue")
ax[0].set_xscale("log")
ax[0].set_xticks(ticks)
ax[0].set_xticklabels([str(t) for t in ticks])
ax[0].minorticks_off()
ax[0].set_xlim(0.8, 125)
ax[0].set_xlabel("n_action_steps (steps executed per inference, log scale)")
ax[0].set_ylabel("success rate (%)")
ax[0].set_title("Success rate (95% CI)")
ax[0].set_ylim(0, 100)

# Right: the two failure modes
ax[1].plot(xs, [d["stuck"] for d in data], marker="o", color="#757575",
           label="no gripper contact (reward 0)")
ax[1].plot(xs, [d["mid"] for d in data], marker="s", color="#ff9800",
           label="failed after contact/lift (reward 1-3)")
ax[1].set_xscale("log")
ax[1].set_xticks(ticks)
ax[1].set_xticklabels([str(t) for t in ticks])
ax[1].minorticks_off()
ax[1].set_xlim(0.8, 125)
ax[1].set_xlabel("n_action_steps (log scale)")
ax[1].set_ylabel("failed episodes (out of 50)")
ax[1].set_title("Failed episodes by type")
ax[1].set_ylim(0, 52)
ax[1].yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax[1].legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig(f"{FIG}/fig1_nsteps_tradeoff.png", dpi=150)
print("saved fig1_nsteps_tradeoff.png")

# ---------- Figure 2: outcome breakdown per setting ----------
settings = {
    "A\nplain BC": "A_chunk1",
    "C\nn=1": "C_replan",
    "B\nn=100": "B_default",
    "D\nensembling": "D_ensemble",
    "n=50": "nsteps50ep_50",
}
names = list(settings)
d2 = [load(f) for f in settings.values()]
stuck = [d["stuck"] for d in d2]
mid = [d["mid"] for d in d2]
succ = [d["success"] for d in d2]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(names, succ, label="success (reward 4)", color="#4caf50")
ax.bar(names, mid, bottom=succ, label="failed after contact/lift (reward 1-3)", color="#ff9800")
ax.bar(names, stuck, bottom=[s + m for s, m in zip(succ, mid)],
       label="no gripper contact (reward 0)", color="#9e9e9e")
ax.set_ylabel("episodes (out of 50)")
ax.set_title("Outcome by execution setting")
for i, d in enumerate(d2):
    ax.text(i, 51, f'{d["rate"]:.0f}%', ha="center")
ax.set_ylim(0, 56)
# legend outside on the right so it does not cover the percentages above the bars
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)

plt.tight_layout()
plt.savefig(f"{FIG}/fig2_outcome_breakdown.png", dpi=150, bbox_inches="tight")
print("saved fig2_outcome_breakdown.png")

# ---------- Figure 3: no perturbation vs. 8 cm perturbation (event-triggered, trigger distance 15 cm) ----------
# One message: without perturbation n=50 is best; under an 8 cm perturbation n=25 is best, ACT's
# ensembling (D) is worst, and a coefficient of -0.02 helps. The ranking at 2 and 4 cm is not stable
# and is only discussed in the README.
fig3_settings = {  # x tick label: (unperturbed folder, suffix of the perturbed runs)
    "n=25": ("nsteps50ep_25", "n25"),
    "n=50": ("nsteps50ep_50", "n50"),
    "B\nn=100": ("B_default", "B"),
    "D\ncoeff 0.01": ("D_ensemble", "D"),
    "D\ncoeff −0.02": ("tem0.02_d0", "Dneg"),
}
conditions = [  # (legend, colour, folder template; None = unperturbed baseline)
    ("no perturbation", "#9e9e9e", None),
    ("cube moved 8 cm instantly", "#257de0", "ev_teleport_d08_{}"),
    ("cube dragged 8 cm at 10 cm/s", "#f47230", "ev_drag_d08_{}"),
]

x = np.arange(len(fig3_settings))
width = 0.27
fig, ax = plt.subplots(figsize=(8, 4.4))
for j, (lab, color, tmpl) in enumerate(conditions):
    folders = [base if tmpl is None else tmpl.format(suf) for base, suf in fig3_settings.values()]
    ds = [load(f) for f in folders]
    assert all(d["n"] == 50 for d in ds), (lab, [d["n"] for d in ds])
    rates = [d["rate"] for d in ds]
    pos = x + (j - 1) * width
    ax.bar(pos, rates, width - 0.03, color=color, label=lab)  # small gap between bars
    for px, r in zip(pos, rates):
        ax.text(px, r + 1.2, f"{r:.0f}%", ha="center", va="bottom", fontsize=8, color="#333333")

ax.set_xticks(x)
ax.set_xticklabels(list(fig3_settings), fontsize=9)
ax.set_ylabel("success rate (%)")
ax.set_ylim(0, 100)
ax.yaxis.grid(True, color="#e5e5e5", lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Success rate when the cube is moved as the gripper approaches")
# legend below the plot so it does not cover the bars
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9, frameon=False)

plt.tight_layout()
plt.savefig(f"{FIG}/fig3_perturbation.png", dpi=150, bbox_inches="tight")
print("saved fig3_perturbation.png")
