"""Print success rate and the per-episode max reward distribution of LeRobot eval_info.json files.

Usage:
    python stage_stats.py /workspace/outputs/eval/<run>/eval_info.json [...]
"""
import json
import sys
from collections import Counter


def find_max_rewards(obj):
    """Return the max reward of every episode.
    The same data may be stored twice in two formats, so the list format is preferred
    and the search stops as soon as it is found."""
    if isinstance(obj, dict):
        if "max_rewards" in obj and isinstance(obj["max_rewards"], list):
            return list(obj["max_rewards"])
        if "max_reward" in obj and "episode_ix" in obj:
            return [obj["max_reward"]]
        found = []
        for v in obj.values():
            found.extend(find_max_rewards(v))
        return found
    if isinstance(obj, list):
        found = []
        for v in obj:
            found.extend(find_max_rewards(v))
        return found
    return []


for path in sys.argv[1:]:
    info = json.load(open(path))
    rewards = find_max_rewards(info["per_task"])
    stages = Counter(int(r) for r in rewards)
    ci = info["overall"].get("pc_success_ci95")
    print(path)
    print("  success rate:", info["overall"]["pc_success"], "%", " 95% CI:", [round(x, 1) for x in ci] if ci else "")
    print("  episodes:", len(rewards))
    print("  max reward reached (reward: episodes):", dict(sorted(stages.items())))
