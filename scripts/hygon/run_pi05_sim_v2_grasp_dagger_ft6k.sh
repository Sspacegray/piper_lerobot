#!/bin/bash
# In-container entry: 6k fine-tuning from pi05_set_the_plates_sim_v2_30k/030000 on 500-ep dataset (+80 grasp-miss DAgger).
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/piper_lerobot/hf
export PYTHONPATH=/workspace/piper_lerobot/src
export HIP_VISIBLE_DEVICES=0,1,2,3
export TZ=Asia/Shanghai

OUT=/disk2/outputs/pi05_set_the_plates_sim_v2_grasp_dagger_ft6k
L=/disk2/outputs/logs
ENTRY=/workspace/piper_lerobot/src/lerobot/scripts/lerobot_train.py
mkdir -p "$L" /workspace/piper_lerobot/work
cd /workspace/piper_lerobot/work

exec accelerate launch --multi_gpu --num_processes=4 --mixed_precision=no \
  "$ENTRY" \
  --dataset.repo_id=local/set_the_plates_sim_v2_grasp_dagger \
  --dataset.root=/disk2/datasets/set_the_plates_sim_v2_grasp_dagger \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=pi05 \
  --policy.pretrained_path=/disk2/outputs/pi05_set_the_plates_sim_v2_30k/checkpoints/030000/pretrained_model \
  --policy.dtype=bfloat16 \
  --policy.use_amp=false \
  --policy.gradient_checkpointing=false \
  --policy.compile_model=false \
  --policy.chunk_size=10 \
  --policy.n_action_steps=10 \
  --policy.optimizer_lr=1.0e-5 \
  --policy.optimizer_betas='[0.9,0.95]' \
  --policy.optimizer_eps=1e-8 \
  --policy.optimizer_weight_decay=1e-10 \
  --policy.optimizer_grad_clip_norm=1.0 \
  --policy.scheduler_warmup_steps=300 \
  --policy.scheduler_decay_steps=6000 \
  --policy.scheduler_decay_lr=1.0e-6 \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=6000 \
  --seed=42 \
  --num_workers=4 \
  --log_freq=50 \
  --save_freq=2000 \
  --save_checkpoint=true \
  --resume=false \
  --wandb.enable=false \
  --output_dir="$OUT" \
  --job_name=pi05_set_the_plates_sim_v2_grasp_dagger_ft6k \
  > "$L/pi05_set_the_plates_sim_v2_grasp_dagger_ft6k.train.log" 2>&1
