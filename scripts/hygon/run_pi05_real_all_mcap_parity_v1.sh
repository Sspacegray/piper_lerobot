#!/bin/bash
# OpenPI-JAX-parity 30k full fine-tune of pi0.5 on 333 real Piper set_the_plates episodes (4xK100 DCU).
# Fixes vs legacy pi05_real_all_mcap_20261119_base_30k_v1:
#   1. FP32 master weights + BF16 AMP + ZeRO-1 sharded FP32 AdamW (eliminates 97.2% pure-BF16 weight freeze)
#   2. Relative / Delta actions (mask=[1,1,1,1,1,1,0]) + chunk_size=25 (matches OpenPI JAX 29999 norm_stats)
#   3. Rank-0 FP32 EMA (decay=0.99, update_every=25) exported directly into pretrained_model/model.safetensors
#   4. Image augmentation enabled (ColorJitter, SharpnessJitter, RandomAffine +/-5deg, 5% translate)
#   5. 3-camera slot alignment (empty_cameras=1) + fix_pad_order=true (-1.0 black letterbox bars)
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/piper_lerobot/hf
export HF_DATASETS_CACHE=/disk2/outputs/cache/hf_datasets
export PYTHONPATH=/workspace/piper_lerobot/src
export HIP_VISIBLE_DEVICES=0,1,2,3
export TZ=Asia/Shanghai

OUT=/disk2/outputs/pi05_real_all_mcap_parity_v1
LOG=/disk2/outputs/logs/pi05_real_all_mcap_parity_v1.train.log
mkdir -p /disk2/outputs/logs /disk2/outputs/cache/hf_datasets
cd /workspace/piper_lerobot/work

exec accelerate launch --multi_gpu --num_processes=4 --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/set_the_plates_real_all_mcap_20261119_v1 \
  --dataset.root=/disk2/datasets/set_the_plates_real_all_mcap_20261119_v1 \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.skip_geometric_on_wrist=true \
  --policy.type=pi05 \
  --policy.pretrained_path=/workspace/piper_lerobot/models/pi05_base \
  --policy.dtype=float32 \
  --policy.use_amp=false \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.chunk_size=25 \
  --policy.n_action_steps=25 \
  --policy.empty_cameras=1 \
  --policy.use_relative_actions=true \
  --policy.fix_pad_order=true \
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
  --ema_decay=0.99 \
  --ema_update_every=25 \
  --ema_device=cpu \
  --shard_optimizer=true \
  --save_optimizer_state=true \
  --output_dir="$OUT" \
  2>&1 | tee -a "$LOG"
