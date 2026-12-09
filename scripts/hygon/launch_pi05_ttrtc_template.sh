#!/bin/bash
# Host-side template launcher on suma (4x Hygon K100 DCU) for Training-Time RTC (arXiv:2512.05964) pi0.5 training.
#
# Usage examples (DO NOT run until you want a Training-Time RTC checkpoint):
#
#   Route A (Fast 8k post-training from an existing 30k checkpoint — recommended first trial):
#     EXP_NAME=pi05_set_the_plates_sim_v2_ttrtc_ft8k \
#     DATASET_DIR=/disk2/datasets/set_the_plates_sim_v2 \
#     INIT_MODEL=/disk2/outputs/pi05_set_the_plates_sim_v2_30k/checkpoints/030000/pretrained_model \
#     RTC_MAX_DELAY=4 STEPS=8000 WARMUP_STEPS=400 LR=1.0e-5 DECAY_LR=1.0e-6 SAVE_FREQ=2000 \
#       bash /mnt/disk2/piper_lerobot/outputs/scripts/launch_pi05_ttrtc_template.sh
#
#   Route B (Full 30k training from pi05_base):
#     EXP_NAME=pi05_set_the_plates_sim_v2_ttrtc_30k \
#     DATASET_DIR=/disk2/datasets/set_the_plates_sim_v2 \
#     INIT_MODEL=/workspace/piper_lerobot/models/pi05_base \
#     RTC_MAX_DELAY=4 STEPS=30000 WARMUP_STEPS=1000 LR=2.5e-5 DECAY_LR=2.5e-6 SAVE_FREQ=5000 \
#       bash /mnt/disk2/piper_lerobot/outputs/scripts/launch_pi05_ttrtc_template.sh
set -euo pipefail

B=/mnt/disk2/piper_lerobot
EXP_NAME="${EXP_NAME:?Please set EXP_NAME (e.g. pi05_set_the_plates_sim_v2_ttrtc_ft8k)}"
DATASET_DIR="${DATASET_DIR:-/disk2/datasets/set_the_plates_sim_v2}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/$(basename "$DATASET_DIR")}"
INIT_MODEL="${INIT_MODEL:-/workspace/piper_lerobot/models/pi05_base}"
RTC_MAX_DELAY="${RTC_MAX_DELAY:-4}"
CHUNK_SIZE="${CHUNK_SIZE:-10}"
STEPS="${STEPS:-30000}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
LR="${LR:-2.5e-5}"
DECAY_LR="${DECAY_LR:-2.5e-6}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
SEED="${SEED:-42}"

if [ "$RTC_MAX_DELAY" -le 0 ] || [ "$RTC_MAX_DELAY" -ge "$CHUNK_SIZE" ]; then
  echo "refusing: RTC_MAX_DELAY=$RTC_MAX_DELAY must satisfy 0 < RTC_MAX_DELAY < CHUNK_SIZE=$CHUNK_SIZE" >&2
  exit 2
fi

OUT="$B/outputs/$EXP_NAME"
LOG="$B/outputs/logs/${EXP_NAME}.train.log"
LINK="/home/suma/piper_lerobot/outputs/logs/${EXP_NAME}.train.log"
NAME="train-${EXP_NAME//_/-}"

mkdir -p "$(dirname "$LOG")"

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "refusing: docker container $NAME already exists" >&2
  exit 3
fi
if [ -e "$OUT" ]; then
  echo "refusing: output dir already exists: $OUT" >&2
  exit 3
fi

touch "$LOG"
if [ -L "$LINK" ]; then
  target=$(readlink -f "$LINK" || true)
  if [ "$target" != "$(readlink -f "$LOG")" ]; then
    echo "refusing: $LINK points at $target, not $LOG" >&2
    exit 3
  fi
elif [ -e "$LINK" ]; then
  echo "refusing: $LINK exists and is not a symlink" >&2
  exit 3
else
  ln -s "$LOG" "$LINK"
  echo "8088 symlink: $LINK -> $LOG"
fi

docker run -d --name "$NAME" \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --group-add video --shm-size 32g --network none \
  -e TZ=Asia/Shanghai \
  -e EXP_NAME="$EXP_NAME" \
  -e DATASET_DIR="$DATASET_DIR" \
  -e DATASET_REPO_ID="$DATASET_REPO_ID" \
  -e INIT_MODEL="$INIT_MODEL" \
  -e RTC_MAX_DELAY="$RTC_MAX_DELAY" \
  -e CHUNK_SIZE="$CHUNK_SIZE" \
  -e STEPS="$STEPS" \
  -e WARMUP_STEPS="$WARMUP_STEPS" \
  -e LR="$LR" \
  -e DECAY_LR="$DECAY_LR" \
  -e BATCH_SIZE="$BATCH_SIZE" \
  -e SAVE_FREQ="$SAVE_FREQ" \
  -e SEED="$SEED" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /home/suma/piper_lerobot:/workspace/piper_lerobot:ro \
  -v /home/suma/piper_lerobot/tools:/workspace/piper_lerobot/tools:ro \
  -v /home/suma/piper_lerobot/datasets:/workspace/piper_lerobot/datasets:ro \
  -v /home/suma/piper_lerobot/models:/workspace/piper_lerobot/models:ro \
  -v /home/suma/piper_lerobot/work:/workspace/piper_lerobot/work \
  -v /home/suma/piper_lerobot/hf:/workspace/piper_lerobot/hf \
  -v /mnt/disk2/piper_lerobot/datasets:/disk2/datasets:ro \
  -v /mnt/disk2/piper_lerobot/outputs:/disk2/outputs \
  lerobot-dcu-env:test bash /disk2/outputs/scripts/run_pi05_ttrtc_template.sh

echo "STARTED $NAME (rtc_training_max_delay=$RTC_MAX_DELAY, steps=$STEPS, init=$INIT_MODEL)"
docker inspect -f 'id={{.Id}} status={{.State.Status}}' "$NAME"
echo "log: $LOG"
echo "8088 scan path: $LINK"
