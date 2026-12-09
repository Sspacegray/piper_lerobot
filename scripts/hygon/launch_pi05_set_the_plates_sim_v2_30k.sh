#!/bin/bash
# Host-side launcher on suma for set_the_plates_sim_v2 30k pi0.5 training.
set -euo pipefail
B=/mnt/disk2/piper_lerobot
SCR="$B/outputs/scripts"
OUT="$B/outputs/pi05_set_the_plates_sim_v2_30k"
LOG="$B/outputs/logs/pi05_set_the_plates_sim_v2_30k.train.log"
LINK=/home/suma/piper_lerobot/outputs/logs/pi05_set_the_plates_sim_v2_30k.train.log
NAME=train-pi05-set-the-plates-sim-v2-30k

mkdir -p "$(dirname "$LOG")"

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "refusing: docker name $NAME already exists" >&2
  exit 3
fi
if [ -e "$OUT" ]; then
  echo "refusing: output dir already exists $OUT" >&2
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
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /home/suma/piper_lerobot:/workspace/piper_lerobot:ro \
  -v /home/suma/piper_lerobot/tools:/workspace/piper_lerobot/tools:ro \
  -v /home/suma/piper_lerobot/datasets:/workspace/piper_lerobot/datasets:ro \
  -v /home/suma/piper_lerobot/models:/workspace/piper_lerobot/models:ro \
  -v /home/suma/piper_lerobot/work:/workspace/piper_lerobot/work \
  -v /home/suma/piper_lerobot/hf:/workspace/piper_lerobot/hf \
  -v /mnt/disk2/piper_lerobot/datasets:/disk2/datasets:ro \
  -v /mnt/disk2/piper_lerobot/outputs:/disk2/outputs \
  lerobot-dcu-env:test bash /disk2/outputs/scripts/run_pi05_set_the_plates_sim_v2_30k.sh

echo "STARTED $NAME"
docker inspect -f 'id={{.Id}} status={{.State.Status}}' "$NAME"
echo "log: $LOG"
echo "8088 scan path: $LINK"
