#!/bin/bash
set -euo pipefail
B=/mnt/disk2/piper_lerobot
QUEUE_LOG=$B/outputs/logs/grbc_auto_queue.log
exec >>"$QUEUE_LOG" 2>&1
printf '\n=== queue started %s ===\n' "$(date -u)"
WAIT_NAME=train-pi05-136-30k
while docker inspect "$WAIT_NAME" >/dev/null 2>&1; do
  state=$(docker inspect -f '{{.State.Status}}' "$WAIT_NAME")
  case "$state" in
    running|created|restarting)
      echo "$(date -u) waiting: $WAIT_NAME state=$state"
      sleep 60
      ;;
    exited|dead)
      break
      ;;
    *)
      echo "$(date -u) unexpected state=$state; stopping queue"
      exit 1
      ;;
  esac
done
if docker inspect "$WAIT_NAME" >/dev/null 2>&1; then
  exit_code=$(docker inspect -f '{{.State.ExitCode}}' "$WAIT_NAME")
  echo "$(date -u) $WAIT_NAME finished with exit_code=$exit_code"
  if [ "$exit_code" != 0 ]; then
    echo "Pi05 training failed; not starting follow-up jobs"
    exit 1
  fi
else
  echo "$(date -u) $WAIT_NAME no longer exists; not starting follow-up jobs"
  exit 1
fi
REVIEW_NAME=grbc-review-noframe136-v1
if [ -f "$B/outputs/grbc/noframe136_v1/review/stats.json" ]; then
  echo "$(date -u) GR-BC review already complete; skipping"
else
  if docker inspect "$REVIEW_NAME" >/dev/null 2>&1; then
    review_state=$(docker inspect -f '{{.State.Status}}' "$REVIEW_NAME")
    if [ "$review_state" = running ] || [ "$review_state" = created ] || [ "$review_state" = restarting ]; then
      echo "Review container already running; stopping queue to avoid duplicate work"
      exit 1
    fi
    docker rm "$REVIEW_NAME" >/dev/null
  fi
  echo "$(date -u) starting GR-BC review"
  docker run --rm --name "$REVIEW_NAME" --cpus=48 --shm-size=8g --network none \
    -v /opt/hyhal:/opt/hyhal:ro \
    -e HIP_VISIBLE_DEVICES= -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 \
    -e PYTHONPATH=/workspace/piper_lerobot_grbc/src \
    -v "$B/code/piper_lerobot_grbc":/workspace/piper_lerobot_grbc:ro \
    -v "$B/datasets":/disk2/datasets:ro \
    -v "$B/outputs":/disk2/outputs \
    -w /workspace/piper_lerobot_grbc \
    lerobot-dcu-env:test bash -lc '
set -euo pipefail
python -m lerobot.policies.grbc.piper_review \
  --run /disk2/outputs/grbc/noframe136_v1/graph_paper \
  --dataset /disk2/outputs/grbc/noframe136_v1/dataset_rw \
  --out /disk2/outputs/grbc/noframe136_v1/review
'
  [ -f "$B/outputs/grbc/noframe136_v1/review/stats.json" ]
  echo "$(date -u) GR-BC review complete"
fi
"$B/outputs/scripts/run_act_noframe136_base_24k.sh"
docker wait train-act-noframe136-base-24k >/dev/null
base_exit=$(docker inspect -f '{{.State.ExitCode}}' train-act-noframe136-base-24k)
echo "$(date -u) baseline ACT finished with exit_code=$base_exit"
if [ "$base_exit" != 0 ]; then
  echo "Baseline ACT failed; not starting GR-BC ACT"
  exit 1
fi
"$B/outputs/scripts/run_act_noframe136_grbc_24k.sh"
docker wait train-act-noframe136-grbc-24k >/dev/null
grpc_exit=$(docker inspect -f '{{.State.ExitCode}}' train-act-noframe136-grbc-24k)
echo "$(date -u) GR-BC ACT finished with exit_code=$grpc_exit"
if [ "$grpc_exit" != 0 ]; then
  exit 1
fi
echo "$(date -u) queue complete"
