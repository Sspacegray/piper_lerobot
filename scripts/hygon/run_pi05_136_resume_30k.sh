#!/bin/bash
# Resume pi0.5 (set_the_plates_real_only_noframe_136) from 20k checkpoint to 30k total steps.
# LR: cosine schedule rebuilt with num_decay_steps=30000 so LR continues from ~8.1e-6 at 20k down to 2.5e-6 at 30k.
# New checkpoints (025000, 030000) go to a NEW output dir; the original 20k run dir stays untouched.
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/piper_lerobot/hf
export PYTHONPATH=/workspace/piper_lerobot/src
export HIP_VISIBLE_DEVICES=0,1,2,3
L=/disk2/outputs/logs
mkdir -p $L
cd /workspace/piper_lerobot/work
accelerate launch --multi_gpu --num_processes=4 --mixed_precision=no \
  /workspace/piper_lerobot/src/lerobot/scripts/lerobot_train.py \
  --config_path=/disk2/outputs/pi05_real_noframe_136_20k/checkpoints/020000/pretrained_model/train_config.json \
  --resume=true \
  --steps=30000 \
  --scheduler.num_decay_steps=30000 \
  --save_freq=5000 \
  --log_freq=50 \
  --wandb.enable=false \
  --output_dir=/disk2/outputs/pi05_real_noframe_136_30k \
  --job_name=pi05_real_noframe_136_30k \
  > $L/pi05_real_noframe_136_30k.train.log 2>&1
echo "PI05 30k exit $?" >> $L/chain_noframe_136_30k.log
chown -R 1000:1000 /disk2/outputs/pi05_real_noframe_136_30k || true
