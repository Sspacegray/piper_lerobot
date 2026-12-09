#!/bin/bash
set -euo pipefail
B=/mnt/disk2/piper_lerobot
CODE=$B/code/piper_lerobot_grbc
HF=/home/suma/piper_lerobot/hf
NAME=train-act-noframe136-base-24k
OUT=$B/outputs/act_noframe136_base_24k
if docker inspect "$NAME" >/dev/null 2>&1; then
  state=$(docker inspect -f '{{.State.Status}}' "$NAME")
  if [ "$state" = running ] || [ "$state" = created ] || [ "$state" = restarting ]; then
    echo "$NAME is already $state" >&2
    exit 1
  fi
  docker rm "$NAME" >/dev/null
fi
if [ -e "$OUT" ]; then
  echo "Refusing to overwrite existing output: $OUT" >&2
  exit 1
fi
mkdir -p "$B/outputs/logs"
docker run -d --name "$NAME" \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --group-add video \
  --shm-size 32g --network none \
  -e TZ=Asia/Shanghai -e HF_HUB_OFFLINE=1 \
  -e HF_HOME=/workspace/hf -e TORCH_HOME=/workspace/hf/torch \
  -e PYTHONPATH=/workspace/piper_lerobot_grbc/src \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$CODE":/workspace/piper_lerobot_grbc:ro \
  -v "$HF":/workspace/hf \
  -v "$B/datasets":/disk2/datasets:ro \
  -v "$B/outputs":/disk2/outputs \
  lerobot-dcu-env:test bash -lc '
set -euo pipefail
cd /workspace/piper_lerobot_grbc
accelerate launch --multi_gpu --num_processes=4 --mixed_precision=no \
  /workspace/piper_lerobot_grbc/src/lerobot/scripts/lerobot_train.py \
  --dataset.repo_id=local/set_the_plates_real_only_noframe_136 \
  --dataset.root=/disk2/datasets/set_the_plates_real_only_noframe_136 \
  --policy.type=act \
  --policy.chunk_size=20 \
  --policy.n_action_steps=10 \
  --policy.optimizer_lr=2e-5 \
  --policy.optimizer_lr_backbone=1e-5 \
  --policy.push_to_hub=false \
  --batch_size=32 \
  --steps=24000 \
  --seed=42 \
  --num_workers=8 \
  --log_freq=100 \
  --save_freq=10000 \
  --wandb.enable=false \
  --output_dir=/disk2/outputs/act_noframe136_base_24k \
  --job_name=act_noframe136_base_24k \
  > /disk2/outputs/logs/act_noframe136_base_24k.train.log 2>&1
'
echo "started $NAME; log: $B/outputs/logs/act_noframe136_base_24k.train.log"
