#!/bin/bash
# GR-BC v1 graph build + weights for the 136-episode no-frame set_the_plates dataset (CPU only, no DCU).
# Outputs: /mnt/disk2/piper_lerobot/outputs/grbc/noframe136_v1/{dataset_rw,graph_paper}
set -euo pipefail
NAME=grbc-noframe136-v1-graph
B=/mnt/disk2/piper_lerobot
mkdir -p $B/outputs/logs
docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME --cpus=48 --shm-size=8g \
  -e HIP_VISIBLE_DEVICES= -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 \
  -e OMP_NUM_THREADS=48 -e MKL_NUM_THREADS=48 \
  -e PYTHONPATH=/workspace/piper_lerobot_grbc/src \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v $B/code/piper_lerobot_grbc:/workspace/piper_lerobot_grbc:ro \
  -v $B/datasets:/disk2/datasets:ro \
  -v $B/outputs:/disk2/outputs \
  -w /workspace/piper_lerobot_grbc \
  lerobot-dcu-env:test bash -c '
set -e
V=/disk2/outputs/grbc/noframe136_v1
date -u
if [ ! -f $V/dataset_rw/meta/info.json ]; then
  python -m lerobot.policies.grbc.make_reward_dataset \
    --src /disk2/datasets/set_the_plates_real_only_noframe_136 --dst $V/dataset_rw --copy-videos
fi
python -m lerobot.policies.grbc.export \
  --dataset $V/dataset_rw \
  --mcr-ckpt /disk2/outputs/grbc/models/mcr/mcr_resnet50.pth \
  --output-dir $V/graph_paper --cache-dir $V/cache \
  --cameras observation.images.cam_head observation.images.cam_right_wrist \
  --preset paper --stride 5 --chunk 10 --n-action-step 10 --min-camera-hits 2 \
  --device cpu --batch-size-mcr 64 > /disk2/outputs/logs/grbc_noframe136_v1_graph_paper.log 2>&1 || { tail -50 /disk2/outputs/logs/grbc_noframe136_v1_graph_paper.log; exit 1; }
tail -5 /disk2/outputs/logs/grbc_noframe136_v1_graph_paper.log
echo GRAPH_DONE; date -u
' > /dev/null
echo "started $NAME; log: $B/outputs/logs/grbc_noframe136_v1_graph_paper.log"
