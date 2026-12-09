#!/bin/bash
# Host-side launcher on suma. Refuses to start unless gate_ready exits 0.
# Never overwrites old runs, never touches other 8088 log files.
set -euo pipefail
B=/mnt/disk2/piper_lerobot
SCR="$B/outputs/scripts"
META="$B/outputs/export_meta/set_the_plates_real_all_mcap_20261119_v1"
OUT="$B/outputs/pi05_real_all_mcap_20261119_base_30k_v1"
LOG="$B/outputs/logs/pi05_real_all_mcap_20261119_base_30k_v1.train.log"
LINK=/home/suma/piper_lerobot/outputs/logs/pi05_real_all_mcap_20261119_base_30k_v1.train.log
NAME=train-pi05-all-mcap-20261119-base-30k-v1
GATE_JSON="$META/gate_last.json"

python3 "$SCR/gate_ready_pi05_real_all_mcap_20261119_base_30k_v1.py" --json-out "$GATE_JSON"
mkdir -p "$(dirname "$LOG")" "$META"

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "refusing: docker name $NAME already exists (not removed automatically)" >&2
  docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}}' "$NAME" >&2 || true
  exit 3
fi
if [ -e "$OUT" ]; then
  echo "refusing: output dir already exists $OUT" >&2
  exit 3
fi

# Log lives on disk2; 8088 only gets a new symlink for this run.
touch "$LOG"
if [ -L "$LINK" ]; then
  target=$(readlink -f "$LINK" || true)
  if [ "$target" != "$(readlink -f "$LOG")" ]; then
    echo "refusing: $LINK points at $target, not $LOG" >&2
    exit 3
  fi
elif [ -e "$LINK" ]; then
  echo "refusing: $LINK exists and is not a symlink; will not overwrite old logs" >&2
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
  lerobot-dcu-env:test bash /disk2/outputs/scripts/run_pi05_real_all_mcap_20261119_base_30k_v1.sh

echo "STARTED $NAME"
docker inspect -f 'id={{.Id}} status={{.State.Status}}' "$NAME"
echo "log: $LOG"
echo "8088 scan path: $LINK"
