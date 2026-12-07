#!/bin/bash
# Setting A: plain BC (no action chunking)
# The only difference from the baseline: chunk_size=1, n_action_steps=1
cd /workspace
mkdir -p outputs/train

lerobot-train \
  --policy.type=act \
  --policy.chunk_size=1 \
  --policy.n_action_steps=1 \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
  --env.type=aloha \
  --env.task=AlohaTransferCube-v0 \
  --output_dir=outputs/train/act_chunk1 \
  --job_name=act_chunk1 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=100000 \
  --env_eval_freq=10000 \
  --eval.n_episodes=10 \
  --save_freq=20000 \
  2>&1 | tee outputs/train/act_chunk1.log