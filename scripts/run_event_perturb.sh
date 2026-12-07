#!/bin/bash
# Event-triggered perturbation experiment
#   Mode:      teleport (instant move), drag (dragged at 10 cm/s)
#   Distance:  2, 4, 8 cm
#   Settings:  n_action_steps=25, 50, 100 (B), D (coeff 0.01), D (coeff -0.02)
#   Trigger:   designated right-gripper finger < 15 cm from the cube, cube not yet touched
#   Direction: determined by the seed; the cube stays inside the initial-position range
# 50 episodes per run, 2 x 3 x 5 = 30 runs
cd /workspace
MODEL=/workspace/outputs/train/act_baseline/checkpoints/last/pretrained_model
SCRIPT=/workspace/act-project/scripts/eval_perturb_force.py
COMMON="--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=50 --eval.batch_size=10"

export TRIGGER_DIST=0.15
export DRAG_SPEED=0.1
mkdir -p outputs/perturb_logs

run () {  # args: run name, extra policy arguments
  local NAME=$1; shift
  local OUT=outputs/eval/ev_${MODE}_${TAG}_${NAME}
  if [ -f "$OUT/eval_info.json" ]; then
    echo "skip (already done): $OUT"; return
  fi
  rm -rf "$OUT"
  PERTURB_LOG=outputs/perturb_logs/ev_${MODE}_${TAG}_${NAME}.log \
    python $SCRIPT --policy.path=$MODEL "$@" $COMMON --output_dir=$OUT
}

for MODE in teleport drag; do
  export PERTURB_MODE=$MODE
  for DIST in 0.02 0.04 0.08; do
    if [ "$MODE" = "teleport" ]; then export TELEPORT_DIST=$DIST DRAG_DIST=0; else export DRAG_DIST=$DIST TELEPORT_DIST=0; fi
    TAG=d${DIST/0./}   # 0.02 -> d02, 0.04 -> d04, 0.08 -> d08

    run n25  --policy.n_action_steps=25
    run n50  --policy.n_action_steps=50
    run B
    run D    --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01
    run Dneg --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=-0.02
  done
done