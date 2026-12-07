#!/bin/bash
# Sensitivity check: trigger distance 10 cm instead of 15 cm, everything else unchanged
#   Perturbation: dragged 4 cm at 10 cm/s
#   Settings:     n_action_steps=25, 50, 100 (B)
# 50 episodes per run, 3 runs. Output: outputs/eval/ev10_drag_d04_<setting>
cd /workspace
MODEL=/workspace/outputs/train/act_baseline/checkpoints/last/pretrained_model
SCRIPT=/workspace/act-project/scripts/eval_perturb_force.py
COMMON="--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=50 --eval.batch_size=10"

export TRIGGER_DIST=0.10
export DRAG_SPEED=0.1
export PERTURB_MODE=drag DRAG_DIST=0.04 TELEPORT_DIST=0
mkdir -p outputs/perturb_logs

run () {  # args: run name, extra policy arguments
  local NAME=$1; shift
  local OUT=outputs/eval/ev10_drag_d04_${NAME}
  if [ -f "$OUT/eval_info.json" ]; then
    echo "skip (already done): $OUT"; return
  fi
  rm -rf "$OUT"
  PERTURB_LOG=outputs/perturb_logs/ev10_drag_d04_${NAME}.log \
    python $SCRIPT --policy.path=$MODEL "$@" $COMMON --output_dir=$OUT
}

run n25 --policy.n_action_steps=25
run n50 --policy.n_action_steps=50
run B