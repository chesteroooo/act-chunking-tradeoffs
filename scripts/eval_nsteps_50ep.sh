#!/bin/bash
cd /workspace
MODEL=/workspace/outputs/train/act_baseline/checkpoints/last/pretrained_model

for N in 25 50 75; do
  lerobot-eval \
    --policy.path=$MODEL \
    --policy.n_action_steps=$N \
    --env.type=aloha \
    --env.task=AlohaTransferCube-v0 \
    --eval.n_episodes=50 \
    --eval.batch_size=10 \
    --output_dir=outputs/eval/nsteps50ep_$N
done