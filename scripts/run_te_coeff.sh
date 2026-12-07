#!/bin/bash
# Test whether D reacts slowly because old predictions get too much weight:
# vary temporal_ensemble_coeff, 50 episodes each without perturbation and with a 4 cm perturbation
#   coeff > 0: older predictions weigh more (ACT uses 0.01; evaluated as D)
#   coeff = 0: all predictions weigh the same
#   coeff < 0: newer predictions weigh more
cd /workspace
MODEL=/workspace/outputs/train/act_baseline/checkpoints/last/pretrained_model
SCRIPT=/workspace/act-project/scripts/eval_perturb.py
COMMON="--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=50 --eval.batch_size=10 --policy.n_action_steps=1"

export PERTURB_STEP_MIN=100
export PERTURB_STEP_MAX=140
mkdir -p outputs/perturb_logs

for COEFF in 0 -0.02 -0.05; do
  TAG=te${COEFF/-/m}   # 0 -> te0, -0.02 -> tem0.02

  # no perturbation
  PERTURB_DIST=0 python $SCRIPT --policy.path=$MODEL \
    --policy.temporal_ensemble_coeff=$COEFF $COMMON \
    --output_dir=outputs/eval/${TAG}_d0

  # 4 cm perturbation
  PERTURB_DIST=0.04 PERTURB_LOG=outputs/perturb_logs/${TAG}_d04.log \
  python $SCRIPT --policy.path=$MODEL \
    --policy.temporal_ensemble_coeff=$COEFF $COMMON \
    --output_dir=outputs/eval/${TAG}_d04
done