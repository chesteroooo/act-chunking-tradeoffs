#!/bin/bash
# Fixed-time perturbation: 4 execution settings x 2 distances, 50 episodes each
# Timing: one random step between 100 and 140 (2.0-2.8 s) per episode,
#         about 0.2-1 s before the right gripper reaches the cube (~3 s)
cd /workspace
MODEL=/workspace/outputs/train/act_baseline/checkpoints/last/pretrained_model
SCRIPT=/workspace/act-project/scripts/eval_perturb.py
COMMON="--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=50 --eval.batch_size=10"

export PERTURB_STEP_MIN=100
export PERTURB_STEP_MAX=140
mkdir -p outputs/perturb_logs

for DIST in 0.02 0.04; do
  export PERTURB_DIST=$DIST
  TAG=d${DIST/0./}   # 0.02 -> d02, 0.04 -> d04

  # n=25
  PERTURB_LOG=outputs/perturb_logs/n25_$TAG.log python $SCRIPT --policy.path=$MODEL \
    --policy.n_action_steps=25 $COMMON --output_dir=outputs/eval/perturb_n25_$TAG

  # n=50
  PERTURB_LOG=outputs/perturb_logs/n50_$TAG.log python $SCRIPT --policy.path=$MODEL \
    --policy.n_action_steps=50 $COMMON --output_dir=outputs/eval/perturb_n50_$TAG

  # B: n=100 (LeRobot default)
  PERTURB_LOG=outputs/perturb_logs/B_$TAG.log python $SCRIPT --policy.path=$MODEL \
    $COMMON --output_dir=outputs/eval/perturb_B_$TAG

  # D: re-plan every step + temporal ensembling
  PERTURB_LOG=outputs/perturb_logs/D_$TAG.log python $SCRIPT --policy.path=$MODEL \
    --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01 $COMMON \
    --output_dir=outputs/eval/perturb_D_$TAG
done