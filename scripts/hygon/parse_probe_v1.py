#!/usr/bin/env python3
"""Parse the intended train CLI without starting training. Container-only helper."""
from __future__ import annotations

import json
import sys

sys.argv = [
    "parse_probe_v1.py",
    "--dataset.repo_id=local/set_the_plates_real_all_mcap_20261119_v1",
    "--dataset.root=/disk2/datasets/set_the_plates_real_all_mcap_20261119_v1",
    "--dataset.video_backend=pyav",
    "--dataset.image_transforms.enable=false",
    "--policy.type=pi05",
    "--policy.pretrained_path=/workspace/piper_lerobot/models/pi05_base",
    "--policy.dtype=bfloat16",
    "--policy.use_amp=false",
    "--policy.gradient_checkpointing=false",
    "--policy.compile_model=false",
    "--policy.chunk_size=10",
    "--policy.n_action_steps=10",
    "--policy.optimizer_lr=2.5e-5",
    "--policy.optimizer_betas=[0.9,0.95]",
    "--policy.optimizer_eps=1e-8",
    "--policy.optimizer_weight_decay=1e-10",
    "--policy.optimizer_grad_clip_norm=1.0",
    "--policy.scheduler_warmup_steps=1000",
    "--policy.scheduler_decay_steps=30000",
    "--policy.scheduler_decay_lr=2.5e-6",
    "--policy.push_to_hub=false",
    "--batch_size=8",
    "--steps=30000",
    "--seed=42",
    "--num_workers=4",
    "--log_freq=50",
    "--save_freq=5000",
    "--save_checkpoint=true",
    "--resume=false",
    "--wandb.enable=false",
    "--output_dir=/tmp/parse_probe_out_do_not_train",
    "--job_name=pi05_real_all_mcap_20261119_base_30k_v1",
]

from lerobot.configs.train import TrainPipelineConfig  # noqa: E402
from lerobot.configs import parser  # noqa: E402


def _dump(cfg) -> dict:
    pol = cfg.policy
    return {
        "policy_type": getattr(pol, "type", None) or pol.__class__.__name__,
        "dtype": getattr(pol, "dtype", None),
        "use_amp": getattr(pol, "use_amp", None),
        "chunk_size": pol.chunk_size,
        "n_action_steps": pol.n_action_steps,
        "normalization_mapping": {k: str(v) for k, v in dict(pol.normalization_mapping).items()},
        "optimizer_lr": pol.optimizer_lr,
        "optimizer_betas": list(pol.optimizer_betas),
        "optimizer_eps": pol.optimizer_eps,
        "optimizer_weight_decay": pol.optimizer_weight_decay,
        "optimizer_grad_clip_norm": pol.optimizer_grad_clip_norm,
        "scheduler_warmup_steps": pol.scheduler_warmup_steps,
        "scheduler_decay_steps": pol.scheduler_decay_steps,
        "scheduler_decay_lr": pol.scheduler_decay_lr,
        "pretrained_path": str(pol.pretrained_path),
        "video_backend": cfg.dataset.video_backend,
        "image_transforms_enable": cfg.dataset.image_transforms.enable,
        "batch_size": cfg.batch_size,
        "steps": cfg.steps,
        "seed": cfg.seed,
        "num_workers": cfg.num_workers,
        "log_freq": cfg.log_freq,
        "save_freq": cfg.save_freq,
        "save_checkpoint": cfg.save_checkpoint,
        "resume": cfg.resume,
        "wandb_enable": cfg.wandb.enable,
        "output_dir": str(cfg.output_dir),
        "job_name": cfg.job_name,
    }


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    print("PARSE_OK")
    print(json.dumps(_dump(cfg), indent=2))
    return cfg


if __name__ == "__main__":
    main()
