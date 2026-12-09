#!/bin/bash
# In-container entry for independent 30k pi0.5 run on set_the_plates_sim_v2 (420 ep, real-speed-aligned).
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/piper_lerobot/hf
export PYTHONPATH=/workspace/piper_lerobot/src
export HIP_VISIBLE_DEVICES=0,1,2,3
export TZ=Asia/Shanghai

OUT=/disk2/outputs/pi05_set_the_plates_sim_v2_30k
L=/disk2/outputs/logs
ENTRY=/workspace/piper_lerobot/src/lerobot/scripts/lerobot_train.py
mkdir -p "$L" /workspace/piper_lerobot/work
cd /workspace/piper_lerobot/work

exec accelerate launch --multi_gpu --num_processes=4 --mixed_precision=no \
  "$ENTRY" \
  --dataset.repo_id=local/set_the_plates_sim_v2 \
  --dataset.root=/disk2/datasets/set_the_plates_sim_v2 \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=pi05 \
  --policy.pretrained_path=/workspace/piper_lerobot/models/pi05_base \
  --policy.dtype=bfloat16 \
  --policy.use_amp=false \
  --policy.gradient_checkpointing=false \
  --policy.compile_model=false \
  --policy.chunk_size=10 \
  --policy.n_action_steps=10 \
  --policy.optimizer_lr=2.5e-5 \
  --policy.optimizer_betas='[0.9,0.95]' \
  --policy.optimizer_eps=1e-8 \
  --policy.optimizer_weight_decay=1e-10 \
  --policy.optimizer_grad_clip_norm=1.0 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.scheduler_decay_lr=2.5e-6 \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=30000 \
  --seed=42 \
  --num_workers=4 \
  --log_freq=50 \
  --save_freq=5000 \
  --save_checkpoint=true \
  --resume=false \
  --wandb.enable=false \
  --output_dir="$OUT" \
  --job_name=pi05_set_the_plates_sim_v2_30k \
  > "$L/pi05_set_the_plates_sim_v2_30k.train.log" 2>&1
