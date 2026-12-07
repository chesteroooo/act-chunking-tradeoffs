#!/bin/bash
# Setting A: plain BC (chunk_size=1), 50 evaluation episodes
cd /workspace
lerobot-eval \
  --policy.path=/workspace/outputs/train/act_chunk1/checkpoints/last/pretrained_model \
  --env.type=aloha \
  --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=50 \
  --eval.batch_size=10 \
  --output_dir=outputs/eval/A_chunk1