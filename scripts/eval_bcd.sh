#!/bin/bash
cd /workspace
MODEL=outputs/train/act_baseline/checkpoints/last/pretrained_model
COMMON="--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=50 --eval.batch_size=10"

# B: LeRobot default, execute the whole chunk
lerobot-eval --policy.path=$MODEL $COMMON --output_dir=outputs/eval/B_default

# C: re-plan every step, execute only the first action
lerobot-eval --policy.path=$MODEL --policy.n_action_steps=1 $COMMON --output_dir=outputs/eval/C_replan

# D: re-plan every step + temporal ensembling
lerobot-eval --policy.path=$MODEL --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01 $COMMON --output_dir=outputs/eval/D_ensemble