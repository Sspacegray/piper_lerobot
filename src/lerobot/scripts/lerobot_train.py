#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import time
from contextlib import nullcontext
from pprint import pformat
from typing import Any

import torch
from accelerate import Accelerator
from termcolor import colored
from torch.optim import Optimizer

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.utils import cycle
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import close_envs
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.rl.wandb_utils import WandBLogger
from lerobot.scripts.lerobot_eval import eval_policy_all
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    get_step_identifier,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import (
    format_big_number,
    has_method,
    init_logging,
)




class _ModelEMA:
    """Rank-0 FP32 Exponential Moving Average shadow weights (matches OpenPI JAX ema_decay=0.99).

    Lives on CPU by default (0 GB GPU VRAM) with amortized update every `update_every` steps
    using exact effective decay `decay ** update_every`. On checkpoint save, swaps EMA weights
    into `policy` so `pretrained_model/model.safetensors` exports the EMA-smoothed model, then
    restores live training weights before continuing.
    """

    def __init__(self, policy: torch.nn.Module, decay: float, update_every: int = 1, device: str = "cpu"):
        self.decay = float(decay)
        self.update_every = max(1, int(update_every))
        self.eff_decay = self.decay ** self.update_every
        self.device = torch.device(device)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in policy.named_parameters():
                if param.requires_grad and param.is_floating_point():
                    self.shadow[name] = param.detach().to(device=self.device, dtype=torch.float32).clone()

    @torch.no_grad()
    def update(self, policy: torch.nn.Module, step: int) -> bool:
        if step % self.update_every != 0:
            return False
        import os
        d = self.eff_decay
        one_minus_d = 1.0 - d
        prev_threads = torch.get_num_threads()
        if self.device.type == "cpu":
            torch.set_num_threads(min(24, max(prev_threads, (os.cpu_count() or 8) // 2)))
        try:
            for name, param in policy.named_parameters():
                sh = self.shadow.get(name)
                if sh is not None:
                    p_val = param.detach().to(device=self.device, dtype=torch.float32)
                    sh.mul_(d).add_(p_val, alpha=one_minus_d)
        finally:
            if self.device.type == "cpu":
                torch.set_num_threads(prev_threads)
        self.updates += 1
        return True

    @torch.no_grad()
    def swap_in(self, policy: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, param in policy.named_parameters():
            sh = self.shadow.get(name)
            if sh is not None:
                backup[name] = param.data.detach().to(device="cpu", copy=True)
                param.data.copy_(sh.to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore(self, policy: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, param in policy.named_parameters():
            orig = backup.get(name)
            if orig is not None:
                param.data.copy_(orig.to(device=param.device, dtype=param.dtype))

    def save(self, path) -> None:
        from safetensors.torch import save_file
        save_file({k: v.contiguous().cpu() for k, v in self.shadow.items()}, str(path))

    def load(self, path) -> None:
        from safetensors.torch import load_file
        loaded = load_file(str(path), device=str(self.device))
        for k, v in loaded.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.device, dtype=torch.float32))


def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
    lr_scheduler=None,
    lock=None,
) -> tuple[MetricsTracker, dict]:
    """
    Performs a single training step to update the policy's weights.

    This function executes the forward and backward passes, clips gradients, and steps the optimizer and
    learning rate scheduler. Accelerator handles mixed-precision training automatically.

    Args:
        train_metrics: A MetricsTracker instance to record training statistics.
        policy: The policy model to be trained.
        batch: A batch of training data.
        optimizer: The optimizer used to update the policy's parameters.
        grad_clip_norm: The maximum norm for gradient clipping.
        accelerator: The Accelerator instance for distributed training and mixed precision.
        lr_scheduler: An optional learning rate scheduler.
        lock: An optional lock for thread-safe optimizer updates.

    Returns:
        A tuple containing:
        - The updated MetricsTracker with new statistics for this step.
        - A dictionary of outputs from the policy's forward pass, for logging purposes.
    """
    start_time = time.perf_counter()
    policy.train()

    grad_norm = torch.tensor(0.0, device=accelerator.device)
    with accelerator.accumulate(policy):
        with accelerator.autocast():
            loss, output_dict = policy.forward(batch)
        accelerator.backward(loss)
        if accelerator.sync_gradients:
            if grad_clip_norm > 0:
                grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), float("inf"), error_if_nonfinite=False
                )
            with lock if lock is not None else nullcontext():
                optimizer.step()
            optimizer.zero_grad()
            if lr_scheduler is not None:
                lr_scheduler.step()

    # Update internal buffers if policy has update method
    if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

    train_metrics.loss = loss.item()
    train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def train(cfg: TrainPipelineConfig, accelerator: Accelerator | None = None):
    """
    Main function to train a policy.

    This function orchestrates the entire training pipeline, including:
    - Setting up logging, seeding, and device configuration.
    - Creating the dataset, evaluation environment (if applicable), policy, and optimizer.
    - Handling resumption from a checkpoint.
    - Running the main training loop, which involves fetching data batches and calling `update_policy`.
    - Periodically logging metrics, saving model checkpoints, and evaluating the policy.
    - Pushing the final trained model to the Hugging Face Hub if configured.

    Args:
        cfg: A `TrainPipelineConfig` object containing all training configurations.
        accelerator: Optional Accelerator instance. If None, one will be created automatically.
    """
    cfg.validate()

    # Create Accelerator if not provided
    # It will automatically detect if running in distributed mode or single-process mode
    # We set step_scheduler_with_optimizer=False to prevent accelerate from adjusting the lr_scheduler steps based on the num_processes
    # We set find_unused_parameters=True to handle models with conditional computation
    if accelerator is None:
        from accelerate.utils import DistributedDataParallelKwargs

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        grad_accum = max(1, int(getattr(cfg, "gradient_accumulation_steps", 1) or 1))
        accelerator = Accelerator(
            step_scheduler_with_optimizer=False,
            gradient_accumulation_steps=grad_accum,
            kwargs_handlers=[ddp_kwargs],
        )

    init_logging(accelerator=accelerator)

    # Determine if this is the main process (for logging and checkpointing)
    # When using accelerate, only the main process should log to avoid duplicate outputs
    is_main_process = accelerator.is_main_process

    # Only log on main process
    if is_main_process:
        logging.info(pformat(cfg.to_dict()))

    # Initialize wandb only on main process
    if cfg.wandb.enable and cfg.wandb.project and is_main_process:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        if is_main_process:
            logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    # Use accelerator's device
    device = accelerator.device
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Dataset loading synchronization: main process downloads first to avoid race conditions
    if is_main_process:
        logging.info("Creating dataset")
        dataset = make_dataset(cfg)

    accelerator.wait_for_everyone()

    # Now all other processes can safely load the dataset
    if not is_main_process:
        dataset = make_dataset(cfg)

    # Create environment used for evaluating checkpoints during training on simulation data.
    # On real-world data, no need to create an environment as evaluations are done outside train.py,
    # using the eval.py instead, with gym_dora environment and dora-rs.
    eval_env = None
    if cfg.eval_freq > 0 and cfg.env is not None:
        if is_main_process:
            logging.info("Creating env")
        eval_env = make_env(cfg.env, n_envs=cfg.eval.batch_size, use_async_envs=cfg.eval.use_async_envs)

    if is_main_process:
        logging.info("Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )

    # Wait for all processes to finish policy creation before continuing
    accelerator.wait_for_everyone()

    # Compute relative action stats + true global state stats if use_relative_actions is enabled (OpenPI parity)
    processor_stats = dict(dataset.meta.stats)
    if getattr(policy.config, "use_relative_actions", False) and not cfg.resume:
        from lerobot.datasets.compute_stats import compute_global_state_stats, compute_relative_action_stats

        rel_stats = compute_relative_action_stats(
            dataset.hf_dataset,
            dataset.meta.features,
            chunk_size=int(getattr(policy.config, "chunk_size", 10)),
            exclude_joints=list(getattr(policy.config, "relative_exclude_joints", ["gripper"])),
        )
        processor_stats["action"] = rel_stats
        if "observation.state" in dataset.meta.features:
            state_stats = compute_global_state_stats(dataset.hf_dataset, key="observation.state")
            processor_stats["observation.state"] = state_stats
            if is_main_process:
                logging.info(
                    "[OpenPI-Parity] Global state stats ready: q01=%s q99=%s",
                    state_stats["q01"].round(4).tolist(),
                    state_stats["q99"].round(4).tolist(),
                )
        if is_main_process:
            logging.info(
                "[OpenPI-Parity] Relative action stats ready: q01=%s q99=%s",
                rel_stats["q01"].round(4).tolist(),
                rel_stats["q99"].round(4).tolist(),
            )
        if is_main_process and getattr(cfg.dataset.image_transforms, "enable", False) and getattr(cfg.dataset.image_transforms, "skip_geometric_on_wrist", False):
            logging.info("[OpenPI-Parity] Wrist camera photometric-only augmentation active (skip_geometric_on_wrist=True)")

    # Create processors - only provide dataset_stats if not resuming from saved processors
    processor_kwargs = {}
    postprocessor_kwargs = {}
    if (cfg.policy.pretrained_path and not cfg.resume) or not cfg.policy.pretrained_path:
        processor_kwargs["dataset_stats"] = processor_stats

    if cfg.policy.pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": device.type},
        }
        if not cfg.resume:
            processor_kwargs["preprocessor_overrides"]["normalizer_processor"] = {
                "stats": processor_stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            }
            processor_kwargs["preprocessor_overrides"]["rename_observations_processor"] = {
                "rename_map": cfg.rename_map
            }
            postprocessor_kwargs["postprocessor_overrides"] = {
                "unnormalizer_processor": {
                    "stats": processor_stats,
                    "features": policy.config.output_features,
                    "norm_map": policy.config.normalization_mapping,
                },
            }

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)

    step = 0  # number of policy updates (forward + backward + optim)

    if cfg.resume:
        raw_opt_pre = getattr(optimizer, "optimizer", optimizer)
        if type(raw_opt_pre).__name__ == "ZeroRedundancyOptimizer":
            from lerobot.utils.train_utils import (
                TRAINING_STATE_DIR,
                load_rng_state,
                load_scheduler_state,
                load_training_step,
            )
            ts_dir = cfg.checkpoint_path / TRAINING_STATE_DIR
            load_rng_state(ts_dir)
            step = load_training_step(ts_dir)
            if lr_scheduler is not None:
                lr_scheduler = load_scheduler_state(lr_scheduler, ts_dir)
            shard_file = ts_dir / f"optimizer_shard_rank{accelerator.process_index}.pt"
            if shard_file.is_file():
                raw_opt_pre.optim.load_state_dict(torch.load(shard_file, map_location=device, weights_only=False))
                if is_main_process:
                    logging.info("[OpenPI-Parity] Resumed sharded optimizer from %s", ts_dir)
        else:
            step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)

    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        if cfg.env is not None:
            logging.info(f"{cfg.env.task=}")
            logging.info("Creating environment processors")
            env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=cfg.env)
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
        logging.info(f"{dataset.num_episodes=}")
        num_processes = accelerator.num_processes
        effective_bs = cfg.batch_size * num_processes
        logging.info(f"Effective batch size: {cfg.batch_size} x {num_processes} = {effective_bs}")
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # create dataloader for offline training
    if hasattr(cfg.policy, "drop_n_last_frames"):
        shuffle = False
        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=dataset.episodes,
            drop_n_last_frames=cfg.policy.drop_n_last_frames,
            shuffle=True,
        )
    else:
        shuffle = True
        sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=shuffle and not cfg.dataset.streaming,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    # Prepare everything with accelerator
    accelerator.wait_for_everyone()
    if type(optimizer).__name__ == "ZeroRedundancyOptimizer":
        policy, dataloader = accelerator.prepare(policy, dataloader)
    else:
        policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler
        )
    dl_iter = cycle(dataloader)

    policy.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }

    # Use effective batch size for proper epoch calculation in distributed training
    effective_batch_size = cfg.batch_size * accelerator.num_processes
    train_tracker = MetricsTracker(
        effective_batch_size,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )

    # Audit trainable parameter dtypes (catches BF16 master-weight underflow freeze!) and init Rank-0 FP32 EMA
    model_ema = None
    if is_main_process:
        raw_p = accelerator.unwrap_model(policy)
        dtype_counts: dict[str, int] = {}
        for p in raw_p.parameters():
            if p.requires_grad:
                dt = str(p.dtype)
                dtype_counts[dt] = dtype_counts.get(dt, 0) + p.numel()
        logging.info("[OpenPI-Parity] Trainable parameter dtypes: %s | mixed_precision=%s", dtype_counts, accelerator.mixed_precision)
        ema_decay = getattr(cfg, "ema_decay", None)
        if ema_decay is not None and 0.0 < float(ema_decay) < 1.0:
            model_ema = _ModelEMA(
                raw_p,
                decay=float(ema_decay),
                update_every=int(getattr(cfg, "ema_update_every", 1) or 1),
                device=str(getattr(cfg, "ema_device", "cpu") or "cpu"),
            )
            if cfg.resume and cfg.checkpoint_path is not None:
                ema_file = cfg.checkpoint_path / "training_state" / "ema_state.safetensors"
                if ema_file.is_file():
                    model_ema.load(ema_file)
                    logging.info("[OpenPI-Parity] Resumed EMA shadow from %s", ema_file)
            logging.info(
                "[OpenPI-Parity] FP32 EMA active: decay=%.4f update_every=%d eff_decay=%.5f device=%s tensors=%d",
                model_ema.decay, model_ema.update_every, model_ema.eff_decay, model_ema.device, len(model_ema.shadow),
            )
        logging.info("Start offline training on a fixed dataset")

    grad_accum = max(1, int(getattr(cfg, "gradient_accumulation_steps", 1) or 1))
    for _ in range(step, cfg.steps):
        dl_s = 0.0
        output_dict = {}
        for _ga in range(grad_accum):
            start_time = time.perf_counter()
            batch = next(dl_iter)
            batch = preprocessor(batch)
            dl_s += time.perf_counter() - start_time
            train_tracker, output_dict = update_policy(
                train_tracker,
                policy,
                batch,
                optimizer,
                cfg.optimizer.grad_clip_norm,
                accelerator=accelerator,
                lr_scheduler=lr_scheduler,
            )
        train_tracker.dataloading_s = dl_s

        # Note: eval and checkpoint happens *after* the `step`th optimizer update has completed.
        step += 1
        if model_ema is not None:
            model_ema.update(accelerator.unwrap_model(policy), step)
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0 and is_main_process
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps
        is_eval_step = cfg.eval_freq > 0 and step % cfg.eval_freq == 0

        if is_log_step:
            logging.info(train_tracker)
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
            raw_opt = getattr(optimizer, "optimizer", optimizer)
            is_zero_opt = type(raw_opt).__name__ == "ZeroRedundancyOptimizer"
            save_opt_flag = bool(getattr(cfg, "save_optimizer_state", True))
            if is_main_process:
                logging.info(f"Checkpoint policy after step {step}")
                raw_policy = accelerator.unwrap_model(policy)
                ema_backup = None
                if model_ema is not None and model_ema.updates > 0:
                    # Export EMA-smoothed weights in pretrained_model (identical to OpenPI JAX)
                    ema_backup = model_ema.swap_in(raw_policy)
                    logging.info("[OpenPI-Parity] Saving EMA-smoothed weights (%d EMA updates)", model_ema.updates)
                try:
                    save_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        step=step,
                        cfg=cfg,
                        policy=raw_policy,
                        optimizer=(None if (is_zero_opt or not save_opt_flag) else optimizer),
                        scheduler=lr_scheduler,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                    )
                    if model_ema is not None:
                        model_ema.save(checkpoint_dir / "training_state" / "ema_state.safetensors")
                finally:
                    if ema_backup is not None:
                        model_ema.restore(raw_policy, ema_backup)
                update_last_checkpoint(checkpoint_dir)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)

            accelerator.wait_for_everyone()
            if is_zero_opt and save_opt_flag:
                shard_path = checkpoint_dir / "training_state" / f"optimizer_shard_rank{accelerator.process_index}.pt"
                torch.save(raw_opt.optim.state_dict(), shard_path)
                accelerator.wait_for_everyone()

        if cfg.env and is_eval_step:
            if is_main_process:
                step_id = get_step_identifier(step, cfg.steps)
                logging.info(f"Eval policy at step {step}")
                with torch.no_grad(), accelerator.autocast():
                    eval_info = eval_policy_all(
                        envs=eval_env,  # dict[suite][task_id] -> vec_env
                        policy=accelerator.unwrap_model(policy),
                        env_preprocessor=env_preprocessor,
                        env_postprocessor=env_postprocessor,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        n_episodes=cfg.eval.n_episodes,
                        videos_dir=cfg.output_dir / "eval" / f"videos_step_{step_id}",
                        max_episodes_rendered=4,
                        start_seed=cfg.seed,
                        max_parallel_tasks=cfg.env.max_parallel_tasks,
                    )
                # overall metrics (suite-agnostic)
                aggregated = eval_info["overall"]

                # optional: per-suite logging
                for suite, suite_info in eval_info.items():
                    logging.info("Suite %s aggregated: %s", suite, suite_info)

                # meters/tracker
                eval_metrics = {
                    "avg_sum_reward": AverageMeter("∑rwrd", ":.3f"),
                    "pc_success": AverageMeter("success", ":.1f"),
                    "eval_s": AverageMeter("eval_s", ":.3f"),
                }
                eval_tracker = MetricsTracker(
                    cfg.batch_size,
                    dataset.num_frames,
                    dataset.num_episodes,
                    eval_metrics,
                    initial_step=step,
                    accelerator=accelerator,
                )
                eval_tracker.eval_s = aggregated.pop("eval_s")
                eval_tracker.avg_sum_reward = aggregated.pop("avg_sum_reward")
                eval_tracker.pc_success = aggregated.pop("pc_success")
                if wandb_logger:
                    wandb_log_dict = {**eval_tracker.to_dict(), **eval_info}
                    wandb_logger.log_dict(wandb_log_dict, step, mode="eval")
                    wandb_logger.log_video(eval_info["overall"]["video_paths"][0], step, mode="eval")

            accelerator.wait_for_everyone()

    if eval_env:
        close_envs(eval_env)

    if is_main_process:
        logging.info("End of training")

        if cfg.policy.push_to_hub:
            unwrapped_policy = accelerator.unwrap_model(policy)
            unwrapped_policy.push_model_to_hub(cfg)
            preprocessor.push_to_hub(cfg.policy.repo_id)
            postprocessor.push_to_hub(cfg.policy.repo_id)

    # Properly clean up the distributed process group
    accelerator.wait_for_everyone()
    accelerator.end_training()


def main():
    train()


if __name__ == "__main__":
    main()
