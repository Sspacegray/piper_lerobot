#!/bin/bash
# In-container entry for 4x K100 Training-Time RTC pi0.5 run (launched by launch_pi05_ttrtc_template.sh).
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/piper_lerobot/hf
export PYTHONPATH=/workspace/piper_lerobot/src
export HIP_VISIBLE_DEVICES=0,1,2,3
export TZ=Asia/Shanghai

OUT="/disk2/outputs/${EXP_NAME}"
L="/disk2/outputs/logs"
ENTRY=/workspace/piper_lerobot/src/lerobot/scripts/lerobot_train.py
mkdir -p "$L" /workspace/piper_lerobot/work
cd /workspace/piper_lerobot/work

exec accelerate launch --multi_gpu --num_processes=4 --mixed_precision=no \
  "$ENTRY" \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_DIR" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=pi05 \
  --policy.pretrained_path="$INIT_MODEL" \
  --policy.dtype=bfloat16 \
  --policy.use_amp=false \
  --policy.gradient_checkpointing=false \
  --policy.compile_model=false \
  --policy.chunk_size="$CHUNK_SIZE" \
  --policy.n_action_steps="$CHUNK_SIZE" \
  --policy.rtc_training_max_delay="$RTC_MAX_DELAY" \
  --policy.optimizer_lr="$LR" \
  --policy.optimizer_betas='[0.9,0.95]' \
  --policy.optimizer_eps=1e-8 \
  --policy.optimizer_weight_decay=1e-10 \
  --policy.optimizer_grad_clip_norm=1.0 \
  --policy.scheduler_warmup_steps="$WARMUP_STEPS" \
  --policy.scheduler_decay_steps="$STEPS" \
  --policy.scheduler_decay_lr="$DECAY_LR" \
  --policy.push_to_hub=false \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --seed="$SEED" \
  --num_workers=4 \
  --log_freq=50 \
  --save_freq="$SAVE_FREQ" \
  --save_checkpoint=true \
  --resume=false \
  --wandb.enable=false \
  --output_dir="$OUT" \
  --job_name="$EXP_NAME" \
  > "$L/${EXP_NAME}.train.log" 2>&1
