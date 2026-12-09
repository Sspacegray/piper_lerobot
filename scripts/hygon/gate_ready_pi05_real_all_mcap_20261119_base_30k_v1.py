#!/usr/bin/env python3
"""Refuse to start training unless every acceptance condition is true.

A dataset directory existing is not enough. Checks:
  * export report accepted==333 and rejected==0
  * info.json episodes/frames match the report
  * full reader report ok==true
  * migration hash verification ok==true
  * output_dir does not already exist (resume=false, no overwrite)
  * DCU / competing train containers are idle
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

EXPECT_EPS = 333
DATASET = Path("/mnt/disk2/piper_lerobot/datasets/set_the_plates_real_all_mcap_20261119_v1")
META = Path("/mnt/disk2/piper_lerobot/outputs/export_meta/set_the_plates_real_all_mcap_20261119_v1")
OUT = Path("/mnt/disk2/piper_lerobot/outputs/pi05_real_all_mcap_20261119_base_30k_v1")
LOG = Path("/mnt/disk2/piper_lerobot/outputs/logs/pi05_real_all_mcap_20261119_base_30k_v1.train.log")
LINK = Path("/home/suma/piper_lerobot/outputs/logs/pi05_real_all_mcap_20261119_base_30k_v1.train.log")
CONTAINER = "train-pi05-all-mcap-20261119-base-30k-v1"


def loadj(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text())


def cmd_out(args) -> tuple[int, str]:
    try:
        r = subprocess.run(args, check=False, capture_output=True, text=True, timeout=20)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return 99, f"{type(e).__name__}: {e}"


def dcu_busy() -> tuple[bool, str]:
    hy = shutil.which("hy-smi") or "/opt/hyhal/bin/hy-smi"
    if not Path(hy).exists():
        return True, "hy-smi missing; refuse to assume idle"
    rc, out = cmd_out([hy])
    if rc != 0:
        return True, f"hy-smi rc={rc} {out[-400:]}"
    busy_lines = []
    for line in out.splitlines():
        # data rows look like: 0  49C  112W  auto  400W  0%  0.0%  Normal
        parts = line.split()
        if parts and parts[0].isdigit() and "%" in line:
            if not any(tok in ("0%", "0.0%") for tok in parts):
                # still parse VRAM% and HCU% if present
                pcts = [tok for tok in parts if tok.endswith("%")]
                if any(p not in ("0%", "0.0%") for p in pcts):
                    busy_lines.append(line.strip())
    # also catch non-zero like 1% or 12.3%
    import re
    for line in out.splitlines():
        if re.search(r"^\s*\d+\s", line) and re.search(r"\b([1-9][0-9]*(?:\.[0-9]+)?)%", line):
            if line.strip() not in busy_lines:
                busy_lines.append(line.strip())
    if busy_lines:
        return True, "DCU not idle: " + " | ".join(busy_lines)
    return False, "hy-smi all listed devices 0% VRAM/HCU"


def competing_containers() -> tuple[bool, str]:
    rc, out = cmd_out(["docker", "ps", "--format", "{{.Names}} {{.Status}}"])
    if rc != 0:
        return True, f"docker ps failed: {out}"
    running = [ln for ln in out.splitlines() if ln.strip()]
    # Known always-on containers that do not use DCU in the earlier inspect:
    # lerobot-piper-data (sleep infinity, no devices), gifted_hertz (bash).
    # Still refuse if any *train* container is running, or our name already exists running.
    trains = [ln for ln in running if ln.lower().startswith("train-") or "lerobot_train" in ln or CONTAINER in ln]
    return (True, "running train-like: " + "; ".join(trains)) if trains else (False, "no running train containers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    checks = []
    report = loadj(META / "full333_convert.json")
    reader = loadj(META / "full333_reader.json")
    manifest = loadj(META / "manifest.json")
    mig = loadj(META / "migrate_verify.json")
    info_p = DATASET / "meta" / "info.json"
    info = loadj(info_p)

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("dataset_dir", DATASET.is_dir(), str(DATASET))
    add("info_json", info_p.is_file(), str(info_p))
    add("convert_report", report is not None, str(META / "full333_convert.json"))
    add("reader_report", reader is not None, str(META / "full333_reader.json"))
    add("manifest", manifest is not None, str(META / "manifest.json"))
    add("migrate_verify", mig is not None, str(META / "migrate_verify.json"))

    if report is not None:
        acc = [r for r in report if r.get("status") == "accepted"]
        rej = [r for r in report if r.get("status") == "rejected"]
        add("accepted_333", len(acc) == EXPECT_EPS, f"accepted={len(acc)} rejected={len(rej)}")
        add("no_rejects", len(rej) == 0, f"rejected={len(rej)}")
        acc_frames = sum(r.get("frames") or 0 for r in acc)
    else:
        acc, acc_frames = [], None
        add("accepted_333", False, "no report")
        add("no_rejects", False, "no report")

    if info is not None:
        add("info_episodes", int(info.get("total_episodes") or -1) == EXPECT_EPS,
            f"total_episodes={info.get('total_episodes')}")
        if acc_frames is not None:
            add("info_frames", int(info.get("total_frames") or -1) == acc_frames,
                f"info_frames={info.get('total_frames')} report_frames={acc_frames}")
        add("info_fps", int(info.get("fps") or -1) == 10, f"fps={info.get('fps')}")
    else:
        add("info_episodes", False, "missing info.json")

    add("reader_ok", bool(reader and reader.get("ok") is True),
        None if not reader else {"ok": reader.get("ok"), "errors": reader.get("errors")})
    add("manifest_ok", bool(manifest and manifest.get("ok") is True),
        None if not manifest else manifest.get("errors"))
    add("hashes_ok", bool(mig and mig.get("ok") is True),
        None if not mig else mig.get("errors"))

    # Directory existence alone is insufficient: fail if info/report/reader/hashes missing (already covered).
    add("output_dir_absent", not OUT.exists(), f"{OUT} must not exist for resume=false")

    busy, why = dcu_busy()
    add("dcu_idle", not busy, why)
    cbusy, cwhy = competing_containers()
    add("no_competing_train", not cbusy, cwhy)

    # symlink target must not clobber a different existing file
    if LINK.exists() or LINK.is_symlink():
        if LINK.is_symlink() and Path(os.path.realpath(LINK)) == Path(os.path.realpath(LOG)):
            add("8088_link_ok", True, f"{LINK} already points at {LOG}")
        else:
            add("8088_link_ok", False, f"{LINK} exists and is not the new-run symlink; will not overwrite")
    else:
        add("8088_link_ok", True, f"{LINK} can be created -> {LOG}")

    ok = all(c["ok"] for c in checks)
    result = {"ok": ok, "ready_to_start": ok, "checks": checks, "dataset": str(DATASET), "output_dir": str(OUT)}
    text = json.dumps(result, indent=2)
    print(text)
    if a.json_out:
        Path(a.json_out).write_text(text + "\n")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
