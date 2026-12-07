<h1 align="center">Trade-offs in Action Chunking</h1>

<p align="center">
  <b>Execution horizon, temporal ensembling and robustness to perturbations of ACT in ALOHA simulation</b><br>
  <sub>LeRobot 0.7.1 · ACT · <code>AlohaTransferCube-v0</code></sub>
</p>

<p align="center">
  <img src="media/success_n50_ep0.gif" width="480" alt="n=50 success example"><br>
  <sub>n=50, episode 0: the right arm picks up the cube and hands it to the left arm.</sub>
</p>

## Overview

With **one fixed ACT model**, this project varies only how its 100-step action chunk is executed (how many steps before re-planning, `n_action_steps` = *n*, and whether temporal ensembling is used) and measures success, failure modes, and robustness when the cube is moved during the grasp.

1. **Executed steps are a trade-off.** Too few (1-10) and the arms stall; too many (75-100) and the grasp is inaccurate. n=50 is best (82%).
2. **Temporal ensembling (ACT paper) drops the most under perturbation**, despite 76% without it, because older predictions get too much weight. A negative coefficient raises success under a 4 cm perturbation from 14% to 36%.
3. **Under large (8 cm) perturbations, re-planning more often is more robust**, consistently across both trigger types and both perturbation modes. The best setting without perturbation (n=50) is not the best under perturbation (n=25).

## Setup

| | |
|---|---|
| Task | `gym_aloha/AlohaTransferCube-v0`: the right arm picks up a cube and hands it to the left arm |
| Data | `lerobot/aloha_sim_transfer_cube_human` (50 human demonstrations) |
| Model | ACT (LeRobot 0.7.1), chunk_size=100, 100k training steps, other settings default |
| Evaluation | 50 episodes per run, seeds 1000-1049 (same initial cube positions for every setting); 95% Wilson intervals |

| Setting | Training chunk_size | Inference |
|---|:---:|---|
| A plain BC | 1 | predict 1 action per step |
| B (LeRobot default) | 100 | execute all 100 steps, then re-plan |
| C | 100 | re-plan every step, execute only the first action |
| D (ACT paper) | 100 | re-plan every step, execute a weighted average of all past predictions (temporal ensembling, coeff=0.01) |

All settings except A share the same trained model.

## Results

### 1. Executed steps: stalling vs. open-loop error

*Configurations: n=1 to 100 (B); chunk_size=100, no ensembling, no perturbation.*

<p align="center"><img src="figures/fig1_nsteps_tradeoff.png" width="100%" alt="Success rate and failure modes vs. n_action_steps"></p>

| n | 1 | 2 | 5 | 10 | 25 | **50** | 75 | 100 (B) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Success | 0% | 0% | 0% | 8% | 66% | **82%** | 72% | 62% |

- **Stalling (n ≤ 10)**: the arms barely move. Hypothesis: actions are target joint positions, so the first action of a chunk is almost the current position.
- **Open-loop error (n ≥ 75)**: without looking at the scene for long, the grasp position is inaccurate.
- n=50 vs. n=100: p=0.044 (Fisher's exact test), not significant after multiple-comparison correction.

<div align="center">
<table>
  <tr>
    <th>Stalling (n=5)</th>
    <th>Open-loop error (B, n=100)</th>
  </tr>
  <tr>
    <td><img src="media/stall_n5_ep0.gif" width="320" alt="Stalling"></td>
    <td><img src="media/openloop_B_ep3.gif" width="320" alt="Open-loop error"></td>
  </tr>
  <tr>
    <td width="320"><sub>The arms barely move for 8 s.</sub></td>
    <td width="320"><sub>The gripper closes in front of the cube and misses.</sub></td>
  </tr>
</table>
</div>

### 2. Training vs. execution

*Configurations: A, C, B, D and n=50; no perturbation.*

<p align="center"><img src="figures/fig2_outcome_breakdown.png" width="680" alt="Outcome by setting"></p>

- A and C both execute one step at a time and both stall (about 0%); adding ensembling to C gives D (76%). With single-step execution, chunk training alone is not enough; it works only together with ensembling.
- Max reward 0 does not always mean no contact: the reward only counts **one designated finger**, and D's reward-0 episodes do touch the cube.

### 3. Robustness to perturbations

*Configurations: n=25, n=50, B, D (coeff 0.01) and D (coeff −0.02) under the event-triggered perturbation; the figure shows 8 cm, where the ranking is stable.*

When the right gripper's finger comes within 15 cm of the cube, the cube is moved 2, 4 or 8 cm in a seed-determined direction, either **instantly** or **dragged at 10 cm/s** (`scripts/eval_perturb_force.py`, which patches the `gym_aloha` environment without modifying LeRobot).

<p align="center"><img src="figures/fig3_perturbation.png" width="720" alt="Success rate without perturbation and with an 8 cm perturbation"></p>

<div align="center">
<table>
  <tr>
    <th>n=25</th>
    <th>D (coeff 0.01)</th>
  </tr>
  <tr>
    <td><img src="media/drag8_n25_ep2.gif" width="320" alt="n=25, dragged 8 cm"></td>
    <td><img src="media/drag8_D_ep2.gif" width="320" alt="D, dragged 8 cm"></td>
  </tr>
  <tr>
    <td width="320"><sub>Follows the cube and completes the handover.</sub></td>
    <td width="320"><sub>Does not pick up the cube at its new position.</sub></td>
  </tr>
</table>
<sub>Same episode (seed 1002), cube dragged 8 cm.</sub>
</div>

**Why ensembling reacts slowly.** ACT's weights $w_i=\exp(-m\,i)$ with m>0 favour **older** predictions, so the few new predictions that see the moved cube are diluted by up to 100 old ones. Changing only the coefficient (fixed-time perturbation at steps 100-140, cube moved 4 cm) confirms this: favouring newer predictions raises success about 2.5x with almost no cost without perturbation.

<div align="center">

| coeff | Weight favours | No perturbation | 4 cm perturbation |
|:---:|:---:|:---:|:---:|
| 0.01 (ACT) | older | 76% | 14% |
| 0 | uniform | 74% | 18% |
| −0.02 | newer | 74% | **36%** |
| −0.05 | newer, strongly | 66% | 36% |

</div>

## Design notes and limitations

- **Perturbation timing interacts with re-planning timing.** At a 15 cm trigger, B episodes with a shorter wait until the next re-plan succeed more often under a 4 cm perturbation (70% vs. 38%, p=0.002, after ruling out episode difficulty), but not at a 10 cm trigger. Rankings at 2-4 cm are therefore not stable; only the 8 cm ranking is taken as a conclusion.
- All parameters were fixed before seeing the main results; the 15 cm trigger gives about 1.35 s before contact.
- One task, one training seed, simulation only; with 50 episodes per run the 95% intervals are about ±13 points. The stalling hypothesis is not directly verified, and the 8 cm result is not confirmed at other trigger distances.

## Reproduction

Python 3.12, LeRobot 0.7.1 from source (`pip install -e ".[aloha,training]"`), `MUJOCO_GL=egl`.

```bash
# Train (shared by B, C, D); for A add --policy.chunk_size=1 --policy.n_action_steps=1
lerobot-train --policy.type=act --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
  --env.type=aloha --env.task=AlohaTransferCube-v0 --steps=100000 \
  --output_dir=outputs/train/act_baseline

# Evaluate, e.g. n=50 (for D: --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01)
lerobot-eval --policy.path=outputs/train/act_baseline/checkpoints/last/pretrained_model \
  --env.type=aloha --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=50 --eval.batch_size=10 --policy.n_action_steps=50
```

| Scripts (`scripts/`) | Purpose |
|---|---|
| `train_chunk1.sh`, `eval_*.sh` | train A; evaluate A-D and each *n* |
| `eval_perturb.py`, `run_perturb.sh`, `run_te_coeff.sh` | fixed-time perturbation, ensembling coefficients |
| `eval_perturb_force.py`, `run_event_perturb.sh`, `run_sensitivity_10cm.sh` | event-triggered perturbation, 10 cm trigger check |
| `analyze_trace.py`, `analyze_wait.py`, `check_wait_confound.py`, `compare.py` | trigger timing, re-plan wait analysis, significance tests |
| `stage_stats.py`, `plot_results.py` | per-episode statistics, figures |

## License

[MIT](LICENSE)
