"""LeRobot evaluation with the cube moved partway through each episode (fixed-time perturbation).

How: instead of modifying LeRobot or gym-aloha, this script replaces the reset() and step() of the
gym-aloha environment before running. At the perturbation step the cube is moved a fixed distance in
a random direction; everything else is LeRobot's own evaluation pipeline (model loading, pre/post-
processing, statistics and video recording are unchanged).

Usage (all other arguments are the same as lerobot-eval):
    PERTURB_STEP_MIN=100 PERTURB_STEP_MAX=140 PERTURB_DIST=0.03 \
    PERTURB_LOG=/workspace/outputs/perturb.log \
    python eval_perturb.py --policy.path=... --env.type=aloha --env.task=AlohaTransferCube-v0 ...

Environment variables:
    PERTURB_STEP_MIN, PERTURB_STEP_MAX
        Range of steps (inclusive) at which the perturbation happens; one step is drawn per episode.
        The control rate is 50 Hz, so 50 steps = 1 s. Set both to the same value for a fixed step.
        A range is used instead of a single step so the perturbation does not systematically land
        right before some setting's re-planning step (e.g. n=50 re-plans at steps 50, 100, 150),
        which would be unfair to the other settings.
    PERTURB_STEP
        Legacy form: a fixed step (same as MIN = MAX = PERTURB_STEP).
    PERTURB_DIST  Distance the cube is moved (m); 0 = no perturbation.
    PERTURB_LOG   (optional) File that records every perturbation, to confirm it actually happened.
"""
import os

import numpy as np
import gym_aloha.env as aloha_env

_fixed = os.environ.get("PERTURB_STEP")
STEP_MIN = int(os.environ.get("PERTURB_STEP_MIN", _fixed if _fixed is not None else "-1"))
STEP_MAX = int(os.environ.get("PERTURB_STEP_MAX", _fixed if _fixed is not None else "-1"))
DIST = float(os.environ.get("PERTURB_DIST", "0"))
LOG = os.environ.get("PERTURB_LOG")

# Cube in qpos: qpos[16:23] = x, y, z, quaternion (4)
# Cube in qvel: qvel[16:22] = linear velocity (3) + angular velocity (3)
BOX_X, BOX_Y = 16, 17
BOX_QVEL = slice(16, 22)

_orig_reset = aloha_env.AlohaEnv.reset
_orig_step = aloha_env.AlohaEnv.step


def reset(self, seed=None, options=None):
    self._perturb_t = 0
    self._perturb_seed = seed
    # Perturbation step and direction are determined by the seed:
    # same seed -> same initial cube position, same perturbation step, same direction
    rng = np.random.RandomState((seed if seed is not None else 0) + 12345)
    self._perturb_step = int(rng.randint(STEP_MIN, STEP_MAX + 1)) if STEP_MIN >= 0 else -1
    self._perturb_angle = rng.uniform(0, 2 * np.pi)
    return _orig_reset(self, seed=seed, options=options)


def step(self, action):
    t = getattr(self, "_perturb_t", 0)
    if DIST > 0 and t == getattr(self, "_perturb_step", -1):
        physics = self._env.physics
        # Record the task stage at the moment of the perturbation (0 = gripper has not touched the cube)
        try:
            stage = self._env.task.get_reward(physics)
        except Exception:
            stage = "?"
        dx = DIST * np.cos(self._perturb_angle)
        dy = DIST * np.sin(self._perturb_angle)
        before = physics.data.qpos[BOX_X : BOX_Y + 1].copy()
        physics.data.qpos[BOX_X] += dx
        physics.data.qpos[BOX_Y] += dy
        physics.data.qvel[BOX_QVEL] = 0
        physics.forward()  # recompute contacts etc. for the new position (time does not advance)
        if LOG:
            with open(LOG, "a") as f:
                f.write(
                    f"seed={self._perturb_seed} step={t} stage={stage} "
                    f"from=({before[0]:.3f},{before[1]:.3f}) "
                    f"move=({dx:+.3f},{dy:+.3f})\n"
                )
    self._perturb_t = t + 1
    return _orig_step(self, action)


aloha_env.AlohaEnv.reset = reset
aloha_env.AlohaEnv.step = step

from lerobot.scripts.lerobot_eval import main  # noqa: E402  (must be imported after the patch)

if __name__ == "__main__":
    main()
