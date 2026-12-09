#!/usr/bin/env python3
"""Run-local train entry: identical to the shared lerobot_train.py except step 1000
is also a full native checkpoint (model + optimizer + scheduler + training_state).

Does NOT modify /workspace/piper_lerobot/src (or the host repo). The only change is
appending `or step == 1000` to the existing is_saving_step condition. The native
save_checkpoint() path is left untouched.

A bare exec() of the patched source in a minimal globals dict breaks draccus:
TrainPipelineConfig is not resolved as a dataclass. This wrapper therefore writes a
patched copy next to itself and os.execv's into that file so the parser sees a real
module, same as launching lerobot_train.py directly.

Usage (inside the training container):
  python /disk2/outputs/scripts/lerobot_train_early1000.py [lerobot_train args...]
  python /disk2/outputs/scripts/lerobot_train_early1000.py --check-only
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CANDIDATE_SRCS = [
    Path("/workspace/piper_lerobot/src/lerobot/scripts/lerobot_train.py"),
    Path("/home/suma/piper_lerobot/src/lerobot/scripts/lerobot_train.py"),
]
OLD = "is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps"
NEW = "is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps or step == 1000"
IMPL_NAME = "_lerobot_train_early1000_impl.py"


def resolve_src() -> Path:
    for p in CANDIDATE_SRCS:
        if p.is_file():
            return p
    raise SystemExit("lerobot_train.py not found in expected container/host paths")


def patched_source(src: Path) -> str:
    text = src.read_text()
    n = text.count(OLD)
    if n == 0:
        raise SystemExit(f"save condition not found in {src}; refusing to start")
    if n != 1:
        raise SystemExit(f"save condition matched {n} times in {src}; refusing to start")
    if "or step == 1000" in text:
        raise SystemExit(f"{src} already contains an early-1000 condition; refusing double patch")
    return text.replace(OLD, NEW, 1)


def impl_path() -> Path:
    return Path(__file__).resolve().parent / IMPL_NAME


def write_impl(src: Path) -> Path:
    patched = patched_source(src)
    compile(patched, str(src), "exec")
    dest = impl_path()
    dest.write_text(patched)
    if NEW not in dest.read_text() or dest.read_text().count(NEW) != 1:
        raise SystemExit("patch did not apply as expected")
    if dest.read_text().count(OLD) != 1:
        raise SystemExit("unpatched save condition still present or count unexpected")
    return dest


def check_only() -> int:
    src = resolve_src()
    dest = write_impl(src)
    print(f"CHECK_OK src={src} impl={dest} early_ckpt_step=1000 native_save_path_unchanged=1")
    return 0


def main() -> None:
    if "--check-only" in sys.argv:
        sys.exit(check_only())
    src = resolve_src()
    dest = write_impl(src)
    os.execv(sys.executable, [sys.executable, str(dest), *sys.argv[1:]])


if __name__ == "__main__":
    main()
