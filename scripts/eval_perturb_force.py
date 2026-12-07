"""Event-triggered perturbation: the cube is dragged, pushed or teleported as the gripper approaches.

Trigger (shared by all modes):
  Fires when the distance between the cube and the designated right-gripper finger drops below
  TRIGGER_DIST while the gripper has not yet touched the cube (task stage = 0).
  At most once per episode. If the cube has already been touched when the trigger distance is reached,
  nothing is done and the event is logged as skip.
  -> every episode and every setting is perturbed at the same stage of the task.

Perturbation modes (PERTURB_MODE):
  drag      : like someone dragging the cube away by hand. The cube slides in one direction at a
              constant speed DRAG_SPEED until it has moved DRAG_DIST. It passes continuously through the
              intermediate positions and is blocked if it hits the arm or gripper.
              Distance and duration are both exactly controlled (duration = distance / speed).
  push      : a horizontal force of PUSH_FORCE newtons is applied for PUSH_STEPS steps and the cube then
              slides under friction (a short push is like a flick; the distance varies between episodes
              and the force has to be calibrated first). Not used in the reported experiments.
  teleport  : the cube is moved TELEPORT_DIST metres instantly (same as eval_perturb.py, but event-triggered).

One factor is changed at a time:
    fixed time + teleport      ->  event trigger + teleport : only the trigger changes
    event trigger + teleport   ->  event trigger + drag     : only the perturbation mode changes (same distance)

Usage (all other arguments are the same as lerobot-eval):
    PERTURB_MODE=drag DRAG_DIST=0.04 DRAG_SPEED=0.1 TRIGGER_DIST=0.15 PERTURB_LOG=... \
      python eval_perturb_force.py ...
    PERTURB_MODE=teleport TELEPORT_DIST=0.04 TRIGGER_DIST=0.15 PERTURB_LOG=... \
      python eval_perturb_force.py ...

Environment variables:
    PERTURB_MODE      drag, push or teleport; default drag
    DRAG_DIST         (drag) total drag distance (m); 0 = no perturbation
    DRAG_SPEED        (drag) drag speed (m/s); default 0.1 (10 cm/s)
    PUSH_FORCE        (push) force (N); 0 = no perturbation
    PUSH_STEPS        (push) number of steps the force is applied (50 Hz, 5 steps = 0.1 s); default 5
    TELEPORT_DIST     (teleport) distance of the instant move (m); 0 = no perturbation
    TRIGGER_DIST      trigger distance (m) between finger and cube centre; default 0.15
    TRIGGER_MIN_STEP  earliest step at which the trigger may fire; default 20
    SETTLE_STEPS      steps after the perturbation ends at which the actual cube displacement is logged; default 5
    KEEP_IN_RANGE     1 (default): only use directions that keep the cube inside the initial-position
                      range after the move (drag, teleport)
    KEEP_MARGIN       how far (m) to shrink that range inwards; default 0.01
    TRACE_ONLY        1: trace mode. No perturbation; only log the steps at which the finger first comes
                      within 25/20/15/10/8/5 cm and the step of first contact (used to choose the trigger distance)
    PERTURB_LOG       (optional) file that records every trigger
"""
import os

import numpy as np
import gym_aloha.env as aloha_env

MODE = os.environ.get("PERTURB_MODE", "drag")
DRAG_DIST = float(os.environ.get("DRAG_DIST", "0"))
DRAG_SPEED = float(os.environ.get("DRAG_SPEED", "0.1"))
FORCE = float(os.environ.get("PUSH_FORCE", "0"))
PUSH_STEPS = int(os.environ.get("PUSH_STEPS", "5"))
TELEPORT = float(os.environ.get("TELEPORT_DIST", "0"))
TRIGGER_DIST = float(os.environ.get("TRIGGER_DIST", "0.15"))
MIN_STEP = int(os.environ.get("TRIGGER_MIN_STEP", "20"))
SETTLE = int(os.environ.get("SETTLE_STEPS", "5"))
LOG = os.environ.get("PERTURB_LOG")

DT = 0.02  # 0.02 s per step (50 Hz)
DRAG_STEPS = int(round(DRAG_DIST / DRAG_SPEED / DT)) if DRAG_SPEED > 0 else 0

ENABLED = (
    (MODE == "drag" and DRAG_DIST > 0)
    or (MODE == "push" and FORCE > 0)
    or (MODE == "teleport" and TELEPORT > 0)
)

# Trace mode: no perturbation; only record when the finger gets close to the cube and when it first touches it.
# Used to choose the trigger distance: how much time is left to react between entering a distance and contact.
TRACE_ONLY = os.environ.get("TRACE_ONLY", "0") == "1"
TRACE_THRESHOLDS = [0.25, 0.20, 0.15, 0.10, 0.08, 0.05]
if TRACE_ONLY:
    ENABLED = False

# Range of initial cube positions (sample_box_pose in gym_aloha/utils.py): x 0.0-0.2, y 0.4-0.6.
# After a drag or teleport the cube must stay inside this range (shrunk by KEEP_MARGIN);
# otherwise a failure could be due to an unseen position rather than a slow reaction.
X_RANGE = (0.0, 0.2)
Y_RANGE = (0.4, 0.6)
KEEP_IN_RANGE = os.environ.get("KEEP_IN_RANGE", "1") == "1"
KEEP_MARGIN = float(os.environ.get("KEEP_MARGIN", "0.01"))
MOVE_DIST = {"drag": DRAG_DIST, "teleport": TELEPORT}.get(MODE, 0.0)

BOX_GEOM = "red_box"
FINGER_GEOM = "vx300s_right/10_right_gripper_finger"  # the same finger the reward function checks
BOX_X, BOX_Y = 16, 17  # cube position in qpos
BOX_QVEL = slice(16, 22)  # cube velocity in qvel (linear 3 + angular 3)

_orig_reset = aloha_env.AlohaEnv.reset
_orig_step = aloha_env.AlohaEnv.step


def box_body_id(physics):
    gid = physics.model.name2id(BOX_GEOM, "geom")
    return int(physics.model.geom_bodyid[gid])


def finger_box_dist(physics):
    box = physics.named.data.geom_xpos[BOX_GEOM]
    finger = physics.named.data.geom_xpos[FINGER_GEOM]
    return float(np.linalg.norm(box - finger))


def box_xy(physics):
    return physics.named.data.geom_xpos[BOX_GEOM][:2].copy()


def choose_angle(self, start_xy):
    """Take the first of this episode's pre-drawn directions that keeps the cube in range after the move.
    The direction sequence depends only on the seed, and before the trigger the cube has not been
    touched, so its position also depends only on the seed. Every setting therefore gets the same
    direction in the same episode (fair comparison)."""
    if not KEEP_IN_RANGE or MOVE_DIST <= 0:
        return self._p_angles[0], 1
    lo_x, hi_x = X_RANGE[0] + KEEP_MARGIN, X_RANGE[1] - KEEP_MARGIN
    lo_y, hi_y = Y_RANGE[0] + KEEP_MARGIN, Y_RANGE[1] - KEEP_MARGIN
    for i, a in enumerate(self._p_angles):
        x = start_xy[0] + MOVE_DIST * np.cos(a)
        y = start_xy[1] + MOVE_DIST * np.sin(a)
        if lo_x <= x <= hi_x and lo_y <= y <= hi_y:
            return a, i + 1
    # None fits (distance too large): move towards the centre of the range instead
    center = np.array([(X_RANGE[0] + X_RANGE[1]) / 2, (Y_RANGE[0] + Y_RANGE[1]) / 2])
    v = center - start_xy
    return float(np.arctan2(v[1], v[0])), -1


def _log(line):
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def reset(self, seed=None, options=None):
    self._p_t = 0
    self._p_seed = seed
    self._p_triggered = False
    self._p_active_left = 0  # remaining steps of an ongoing drag / push
    self._p_measure_at = -1
    self._p_start_xy = None
    # The direction is determined by the seed: same seed -> same initial cube position, same direction
    rng = np.random.RandomState((seed if seed is not None else 0) + 12345)
    self._p_trace = {}  # trace mode: first step at which each threshold was reached
    self._p_contact = None  # trace mode: step of first contact with the cube
    self._p_angles = rng.uniform(0, 2 * np.pi, size=100)  # candidate directions, tried in order
    self._p_angle = self._p_angles[0]
    return _orig_reset(self, seed=seed, options=options)


def step(self, action):
    t = getattr(self, "_p_t", 0)
    physics = self._env.physics

    # 0. Trace mode: record timings, no perturbation
    if TRACE_ONLY and self._p_contact is None and t >= MIN_STEP:
        d = finger_box_dist(physics)
        for th in TRACE_THRESHOLDS:
            if th not in self._p_trace and d < th:
                self._p_trace[th] = t
        try:
            stage = self._env.task.get_reward(physics)
        except Exception:
            stage = 0
        if stage >= 1:
            self._p_contact = t
            parts = " ".join(f"d{int(th * 100)}cm={self._p_trace.get(th, -1)}" for th in TRACE_THRESHOLDS)
            _log(f"seed={self._p_seed} contact={t} {parts}")

    # 1. Check whether to trigger
    if ENABLED and not self._p_triggered and t >= MIN_STEP:
        d = finger_box_dist(physics)
        if d < TRIGGER_DIST:
            self._p_triggered = True
            try:
                stage = self._env.task.get_reward(physics)
            except Exception:
                stage = -1
            if stage == 0:
                self._p_start_xy = box_xy(physics)
                self._p_angle, tries = choose_angle(self, self._p_start_xy)
                direction = np.array([np.cos(self._p_angle), np.sin(self._p_angle)])
                if MODE == "drag":
                    self._p_active_left = DRAG_STEPS
                elif MODE == "push":
                    self._p_active_left = PUSH_STEPS
                else:  # teleport
                    physics.data.qpos[BOX_X] += TELEPORT * direction[0]
                    physics.data.qpos[BOX_Y] += TELEPORT * direction[1]
                    physics.data.qvel[BOX_QVEL] = 0
                    physics.forward()
                    self._p_measure_at = t + SETTLE
                _log(f"seed={self._p_seed} step={t} event={MODE} dist={d:.3f} stage={stage} "
                     f"from=({self._p_start_xy[0]:.3f},{self._p_start_xy[1]:.3f}) "
                     f"angle={np.degrees(self._p_angle):.0f}deg tries={tries}")
            else:
                _log(f"seed={self._p_seed} step={t} event=skip dist={d:.3f} stage={stage}")

    # 2. Drag / push in progress
    active = self._p_active_left > 0
    if active:
        direction = np.array([np.cos(self._p_angle), np.sin(self._p_angle)])
        if MODE == "drag":
            # Move the cube a small step along the direction every step (speed x 0.02 s, about 2 mm at
            # 10 cm/s) for DRAG_STEPS consecutive steps, so it looks like it is being dragged by hand.
            # (A first version set the velocity each step instead, but the cube is light and friction
            #  is high, so friction stopped it at the start of every step and it only travelled about
            #  half the target distance. Hence the position is moved directly.)
            physics.data.qpos[BOX_X] += DRAG_SPEED * DT * direction[0]
            physics.data.qpos[BOX_Y] += DRAG_SPEED * DT * direction[1]
            physics.data.qvel[BOX_QVEL] = 0
            physics.forward()
        else:  # push
            physics.data.xfrc_applied[box_body_id(physics), :3] = [
                FORCE * direction[0], FORCE * direction[1], 0.0
            ]

    out = _orig_step(self, action)

    if active:
        self._p_active_left -= 1
        if self._p_active_left == 0:
            if MODE == "drag":
                physics.data.qvel[BOX_QVEL] = 0  # release the cube at the target position
            else:
                physics.data.xfrc_applied[box_body_id(physics), :] = 0.0
            self._p_measure_at = t + SETTLE

    # 3. Shortly after the perturbation ends, log how far the cube actually moved
    #    (the arm may also touch the cube during this time, so this is the displacement
    #     after perturbation + arm interaction)
    if t == self._p_measure_at and self._p_start_xy is not None:
        moved = float(np.linalg.norm(box_xy(physics) - self._p_start_xy))
        _log(f"seed={self._p_seed} step={t} event=moved dist_moved={moved:.3f}")

    self._p_t = t + 1
    return out


aloha_env.AlohaEnv.reset = reset
aloha_env.AlohaEnv.step = step

from lerobot.scripts.lerobot_eval import main  # noqa: E402  (must be imported after the patch)

if __name__ == "__main__":
    main()
