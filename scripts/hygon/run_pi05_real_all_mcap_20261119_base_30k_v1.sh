#!/bin/bash
# In-container entry for an independent 30k pi0.5 run from pi05_base.
# Do not reuse 136 20k/30k optimizer state. Do not overwrite old output dirs.
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/piper_lerobot/hf
export PYTHONPATH=/workspace/piper_lerobot/src
export HIP_VISIBLE_DEVICES=0,1,2,3
export TZ=Asia/Shanghai

OUT=/disk2/outputs/pi05_real_all_mcap_20261119_base_30k_v1
L=/disk2/outputs/logs
ENTRY=/disk2/outputs/scripts/lerobot_train_early1000.py
mkdir -p "$L" /workspace/piper_lerobot/work
cd /workspace/piper_lerobot/work

if [ ! -f "$ENTRY" ]; then
  echo "missing $ENTRY" >&2
  exit 2
fi
python "$ENTRY" --check-only

# Explicit overrides (do not rely on pi05_base card defaults: chunk 50 / float32).
# normalization_mapping is PI05Config default VISUAL=IDENTITY, STATE/ACTION=QUANTILES
# (same as pi05_real_noframe_136_20k train_config.json). Dotted CLI keys are not accepted by draccus.
# Scheduler is taken from policy.scheduler_* on a fresh start; decay MUST be 30000.
# save_freq=5000 keeps 5k/10k/15k/20k/25k/30k; the entry also writes a full ckpt at 1000.
exec accelerate launch --multi_gpu --num_processes=4 --mixed_precision=no \
  "$ENTRY" \
  --dataset.repo_id=local/set_the_plates_real_all_mcap_20261119_v1 \
  --dataset.root=/disk2/datasets/set_the_plates_real_all_mcap_20261119_v1 \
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
  --job_name=pi05_real_all_mcap_20261119_base_30k_v1 \
  > "$L/pi05_real_all_mcap_20261119_base_30k_v1.train.log" 2>&1
