#!/usr/bin/env python3
"""CPU-only structural verification of a saved checkpoint (default: step 15000).

Does not load weights into a training process, does not touch GPUs, does not
resume or overwrite the running job. This is file/header/schema validation,
not a restore test.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

SHANGHAI = timezone(timedelta(hours=8))

STEP = 15000
CKPT = Path(f"/mnt/disk2/piper_lerobot/outputs/pi05_real_all_mcap_20261119_base_30k_v1/checkpoints/{STEP:06d}")
PREV_KEEP = [Path("/mnt/disk2/piper_lerobot/outputs/pi05_real_all_mcap_20261119_base_30k_v1/checkpoints/001000"), Path("/mnt/disk2/piper_lerobot/outputs/pi05_real_all_mcap_20261119_base_30k_v1/checkpoints/005000"), Path("/mnt/disk2/piper_lerobot/outputs/pi05_real_all_mcap_20261119_base_30k_v1/checkpoints/010000")]
RUN = Path("/mnt/disk2/piper_lerobot/outputs/pi05_real_all_mcap_20261119_base_30k_v1")
LAST = RUN / "checkpoints" / "last"
REF = Path("/mnt/disk2/piper_lerobot/outputs/pi05_real_noframe_136_20k/checkpoints/005000")
LOG = Path("/mnt/disk2/piper_lerobot/outputs/logs/pi05_real_all_mcap_20261119_base_30k_v1.train.log")
OUT = Path(f"/mnt/disk2/piper_lerobot/outputs/docs/pi05_real_all_mcap_20261119_base_30k_v1/ckpt_{STEP:06d}_verify.json")

EXPECTED_RELPATHS = [
    "pretrained_model/config.json",
    "pretrained_model/model.safetensors",
    "pretrained_model/train_config.json",
    "pretrained_model/policy_preprocessor.json",
    "pretrained_model/policy_preprocessor_step_2_normalizer_processor.safetensors",
    "pretrained_model/policy_postprocessor.json",
    "pretrained_model/policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    "training_state/training_step.json",
    "training_state/rng_state.safetensors",
    "training_state/optimizer_state.safetensors",
    "training_state/optimizer_param_groups.json",
    "training_state/scheduler_state.json",
]


def now_sh() -> str:
    return datetime.now(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S %Z")


def file_info(p: Path) -> dict:
    st = p.stat()
    return {
        "path": str(p),
        "exists": True,
        "is_file": p.is_file(),
        "is_dir": p.is_dir(),
        "is_symlink": p.is_symlink(),
        "size": st.st_size,
        "mtime_shanghai": datetime.fromtimestamp(st.st_mtime, SHANGHAI).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "mode": oct(st.st_mode & 0o777),
        "readable": os.access(p, os.R_OK),
    }


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def parse_safetensors_header(p: Path) -> dict:
    """Read only the safetensors header. Never maps the tensor payload."""
    size = p.stat().st_size
    with p.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{p} too small to be safetensors")
        header_len = int.from_bytes(hdr_len_bytes, "little")
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            raise ValueError(f"{p} implausible header_len={header_len}")
        raw = f.read(header_len)
        if len(raw) != header_len:
            raise ValueError(f"{p} truncated header: got {len(raw)} expected {header_len}")
    header = json.loads(raw)
    metadata = header.pop("__metadata__", None)
    tensors = {}
    max_end = 0
    for name, info in header.items():
        if not isinstance(info, dict) or "dtype" not in info or "shape" not in info or "data_offsets" not in info:
            raise ValueError(f"{p} tensor {name} missing dtype/shape/data_offsets")
        start, end = info["data_offsets"]
        if start < 0 or end < start:
            raise ValueError(f"{p} tensor {name} bad offsets {start},{end}")
        max_end = max(max_end, end)
        tensors[name] = {"dtype": info["dtype"], "shape": info["shape"], "nbytes": end - start}
    data_start = 8 + header_len
    expected_size = data_start + max_end
    return {
        "path": str(p),
        "file_size": size,
        "header_len": header_len,
        "data_start": data_start,
        "payload_end": data_start + max_end,
        "size_matches_header": size == expected_size,
        "n_tensors": len(tensors),
        "tensor_names": sorted(tensors),
        "dtype_counts": _count([t["dtype"] for t in tensors.values()]),
        "metadata": metadata,
        "header_ok": True,
        "size_expected": expected_size,
    }


def _count(items):
    out = {}
    for x in items:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


def disk_free(path: Path) -> dict:
    st = os.statvfs(path)
    return {
        "path": str(path),
        "size_bytes": st.f_frsize * st.f_blocks,
        "avail_bytes": st.f_frsize * st.f_bavail,
        "used_bytes": st.f_frsize * (st.f_blocks - st.f_bfree),
        "avail_gib": round(st.f_frsize * st.f_bavail / 1024**3, 2),
        "size_gib": round(st.f_frsize * st.f_blocks / 1024**3, 2),
    }


def parse_log_steps(text: str) -> list[dict]:
    import re
    rows = []
    for line in text.splitlines():
        if "step:" not in line or "loss:" not in line:
            continue
        sm = re.search(r"step:(\S+)", line)
        lm = re.search(r"loss:([0-9.eE+-]+)", line)
        tm = re.search(r"INFO (20\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
        gm = re.search(r"grdn:([0-9.eE+-]+)", line)
        lrm = re.search(r"lr:([0-9.eE+-]+)", line)
        if not sm or not lm:
            continue
        rows.append({
            "printed": sm.group(1).rstrip(","),
            "loss": float(lm.group(1)),
            "time": tm.group(1) if tm else None,
            "grdn": float(gm.group(1)) if gm else None,
            "lr": float(lrm.group(1)) if lrm else None,
            "ckpt_line_nearby": "Checkpoint" in line,
        })
    # recover exact steps using log_freq 50
    out = []
    for i, row in enumerate(rows):
        tok = row["printed"]
        if tok.isdigit():
            step = int(tok)
        else:
            step = (i + 1) * 50
        rec = dict(row)
        rec["step"] = step
        rec["finite_loss"] = rec["loss"] == rec["loss"] and rec["loss"] not in {float("inf"), float("-inf")}
        out.append(rec)
    return out


def window_means(recs: list[dict], size: int = 5) -> list[dict]:
    vals = [r["loss"] for r in recs if r.get("finite_loss")]
    windows = []
    if len(vals) < size:
        return windows
    # trailing non-overlapping-ish 5-log-point windows from the end, plus last 4 groups if enough
    n = len(vals)
    # use consecutive groups of `size` ending at the latest
    starts = list(range(0, n - size + 1, size))
    # if we want last complete windows:
    groups = []
    i = n
    while i - size >= 0 and len(groups) < 6:
        groups.append(vals[i - size : i])
        i -= size
    groups.reverse()
    for idx, g in enumerate(groups):
        windows.append({"index": idx, "n": len(g), "mean": round(sum(g) / len(g), 6), "losses": g})
    return windows


def main() -> int:
    errors: list[str] = []
    notes: list[str] = []
    report: dict = {
        "ok": False,
        "verified_at": now_sh(),
        "scope": "file_and_structure_validation_only",
        "resume_restore_tested": False,
        "resume_restore_note": "No checkpoint was loaded into a training process or GPU. This is not a resume/restore test.",
        "ckpt": str(CKPT),
        "errors": errors,
        "notes": notes,
    }

    if not CKPT.is_dir():
        errors.append(f"missing checkpoint dir {CKPT}")
        report["ok"] = False
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2

    files = {}
    for rel in EXPECTED_RELPATHS:
        p = CKPT / rel
        if not p.is_file():
            errors.append(f"missing file {rel}")
            files[rel] = {"path": str(p), "exists": False}
        else:
            files[rel] = file_info(p)
    # unexpected extras
    actual = {str(p.relative_to(CKPT)) for p in CKPT.rglob("*") if p.is_file()}
    extra = sorted(actual - set(EXPECTED_RELPATHS))
    missing = sorted(set(EXPECTED_RELPATHS) - actual)
    report["files"] = files
    report["file_count"] = len(actual)
    report["extra_files"] = extra
    report["missing_files"] = missing
    report["ckpt_du_bytes"] = sum(f["size"] for f in files.values() if f.get("size"))
    report["ckpt_du_gib"] = round(report["ckpt_du_bytes"] / 1024**3, 3)

    # last symlink
    last = {"path": str(LAST), "exists": LAST.exists() or LAST.is_symlink(), "is_symlink": LAST.is_symlink()}
    if LAST.is_symlink() or LAST.exists():
        last["raw_target"] = os.readlink(LAST) if LAST.is_symlink() else None
        try:
            last["resolved"] = str(LAST.resolve())
        except OSError as e:
            last["resolved_error"] = str(e)
            errors.append(f"last symlink resolve failed: {e}")
        if last.get("resolved") != str(CKPT.resolve()):
            notes.append(f"last resolves to {last.get('resolved')} (expected {CKPT})")
            if not str(last.get("resolved", "")).endswith(f"/{STEP:06d}"):
                errors.append(f"last symlink does not point at {STEP:06d}: {last}")
        else:
            last[f"points_at_{STEP:06d}"] = True
    else:
        errors.append("checkpoints/last symlink missing")
    report["last_symlink"] = last

    # Previously saved checkpoints must still be present (keep-all).
    prev_keep_report = []
    for prev in PREV_KEEP:
        item = {"path": str(prev), "exists": prev.is_dir()}
        if not prev.is_dir():
            errors.append(f"previously saved checkpoint missing (keep-all violated): {prev}")
        else:
            missing_prev = [rel for rel in EXPECTED_RELPATHS if not (prev / rel).is_file()]
            item["missing_files"] = missing_prev
            item["du_bytes"] = sum((prev / rel).stat().st_size for rel in EXPECTED_RELPATHS if (prev / rel).is_file())
            if missing_prev:
                errors.append(f"{prev} is missing files: {missing_prev}")
            # compare tensor name sets with the new ckpt for model/optimizer if both exist
        prev_keep_report.append(item)
    report["previous_checkpoints_kept"] = prev_keep_report

    # JSON parses
    jsons = {}
    try:
        step_obj = read_json(CKPT / "training_state/training_step.json")
        jsons["training_step"] = step_obj
        if step_obj.get("step") != STEP:
            errors.append(f"training_step.json step={step_obj.get('step')} expected {STEP}")
    except Exception as e:
        errors.append(f"training_step.json: {e}")

    try:
        sched = read_json(CKPT / "training_state/scheduler_state.json")
        jsons["scheduler_state"] = sched
        required_sched = ["base_lrs", "last_epoch", "_step_count", "_last_lr"]
        for k in required_sched:
            if k not in sched:
                errors.append(f"scheduler_state missing {k}")
        if sched.get("last_epoch") != STEP:
            errors.append(f"scheduler last_epoch={sched.get('last_epoch')} expected {STEP}")
        if sched.get("base_lrs") != [2.5e-5] and sched.get("base_lrs") != [0.000025]:
            # allow float repr
            try:
                if abs(float(sched["base_lrs"][0]) - 2.5e-5) > 1e-12:
                    errors.append(f"scheduler base_lrs={sched.get('base_lrs')} expected [2.5e-05]")
            except Exception:
                errors.append(f"scheduler base_lrs={sched.get('base_lrs')} expected [2.5e-05]")
        if sched.get("_step_count") not in (STEP, STEP + 1):
            notes.append(f"scheduler _step_count={sched.get('_step_count')} (last_epoch={STEP}; {STEP+1} is typical after step)")
    except Exception as e:
        errors.append(f"scheduler_state.json: {e}")

    try:
        groups = read_json(CKPT / "training_state/optimizer_param_groups.json")
        n = len(groups) if isinstance(groups, list) else None
        g0 = groups[0] if isinstance(groups, list) and groups else groups
        jsons["optimizer_param_groups"] = {
            "type": type(groups).__name__,
            "n_groups": n,
            "group0_keys": list(g0.keys()) if isinstance(g0, dict) else None,
            "group0_lr": (g0 or {}).get("lr") if isinstance(g0, dict) else None,
            "group0_betas": (g0 or {}).get("betas") if isinstance(g0, dict) else None,
            "group0_eps": (g0 or {}).get("eps") if isinstance(g0, dict) else None,
            "group0_weight_decay": (g0 or {}).get("weight_decay") if isinstance(g0, dict) else None,
        }
        if not isinstance(groups, list) or not groups:
            errors.append("optimizer_param_groups.json is not a non-empty list")
        else:
            if "lr" not in g0 or "betas" not in g0:
                errors.append(f"optimizer group0 missing lr/betas, keys={list(g0)}")
    except Exception as e:
        errors.append(f"optimizer_param_groups.json: {e}")

    try:
        tcfg = read_json(CKPT / "pretrained_model/train_config.json")
        pol = tcfg.get("policy") or {}
        keep_like = {}

        def walk(obj, prefix=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    lk = str(k).lower()
                    if any(x in lk for x in ("keep", "cleanup", "delete_ckpt", "retain", "save_freq", "save_checkpoint")):
                        keep_like[prefix + str(k)] = v
                    walk(v, prefix + str(k) + ".")

        walk(tcfg)
        jsons["train_config"] = {
            "resume": tcfg.get("resume"),
            "steps": tcfg.get("steps"),
            "batch_size": tcfg.get("batch_size"),
            "seed": tcfg.get("seed"),
            "log_freq": tcfg.get("log_freq"),
            "save_freq": tcfg.get("save_freq"),
            "save_checkpoint": tcfg.get("save_checkpoint"),
            "num_workers": tcfg.get("num_workers"),
            "job_name": tcfg.get("job_name"),
            "output_dir": tcfg.get("output_dir"),
            "dtype": pol.get("dtype"),
            "chunk_size": pol.get("chunk_size"),
            "n_action_steps": pol.get("n_action_steps"),
            "use_amp": pol.get("use_amp"),
            "pretrained_path": pol.get("pretrained_path"),
            "scheduler_warmup_steps": pol.get("scheduler_warmup_steps"),
            "scheduler_decay_steps": pol.get("scheduler_decay_steps"),
            "scheduler_decay_lr": pol.get("scheduler_decay_lr"),
            "optimizer_lr": pol.get("optimizer_lr"),
            "normalization_mapping": pol.get("normalization_mapping"),
            "video_backend": (tcfg.get("dataset") or {}).get("video_backend"),
            "keep_like_fields": keep_like,
        }
        if tcfg.get("save_freq") != 5000:
            errors.append(f"save_freq={tcfg.get('save_freq')} expected 5000")
        if tcfg.get("save_checkpoint") is not True:
            errors.append(f"save_checkpoint={tcfg.get('save_checkpoint')} expected true")
        if tcfg.get("resume") is not False:
            errors.append(f"resume={tcfg.get('resume')} expected false in this independent run config")
        # no keep_last_n style cleanup configured
        for k, v in keep_like.items():
            if "keep" in k.lower() and v not in (None, 0, False, "all"):
                # unknown keep policy — flag if it would delete
                notes.append(f"train_config field {k}={v}")
        if not any("keep" in k.lower() for k in keep_like):
            notes.append("train_config has no keep_last_n/cleanup field; native save keeps written checkpoints unless later code deletes them")
    except Exception as e:
        errors.append(f"train_config.json: {e}")

    try:
        cfg = read_json(CKPT / "pretrained_model/config.json")
        jsons["policy_config_keys"] = list(cfg.keys())
        jsons["policy_config_subset"] = {
            k: cfg.get(k)
            for k in ("type", "dtype", "chunk_size", "n_action_steps", "normalization_mapping")
            if k in cfg or True
        }
        # type may be implicit in some dumps
        if cfg.get("chunk_size") not in (10, None) and "chunk_size" in cfg:
            if cfg.get("chunk_size") != 10:
                errors.append(f"policy config chunk_size={cfg.get('chunk_size')}")
        if cfg.get("n_action_steps") not in (10, None) and "n_action_steps" in cfg:
            if cfg.get("n_action_steps") != 10:
                errors.append(f"policy config n_action_steps={cfg.get('n_action_steps')}")
        if cfg.get("dtype") not in (None, "bfloat16") and "dtype" in cfg:
            if cfg.get("dtype") != "bfloat16":
                errors.append(f"policy config dtype={cfg.get('dtype')}")
    except Exception as e:
        errors.append(f"config.json: {e}")

    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        try:
            obj = read_json(CKPT / "pretrained_model" / name)
            jsons[name] = {
                "type": type(obj).__name__,
                "keys": list(obj.keys()) if isinstance(obj, dict) else None,
                "n_steps": len(obj.get("steps") or obj.get("processors") or []) if isinstance(obj, dict) else None,
            }
            if not isinstance(obj, dict) or not obj:
                errors.append(f"{name} empty or not an object")
        except Exception as e:
            errors.append(f"{name}: {e}")

    report["json"] = jsons

    # safetensors headers
    st_headers = {}
    st_paths = [
        "pretrained_model/model.safetensors",
        "pretrained_model/policy_preprocessor_step_2_normalizer_processor.safetensors",
        "pretrained_model/policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        "training_state/rng_state.safetensors",
        "training_state/optimizer_state.safetensors",
    ]
    for rel in st_paths:
        p = CKPT / rel
        try:
            info = parse_safetensors_header(p)
            # do not dump huge optimizer name lists in full if very large — keep counts + sample
            names = info.pop("tensor_names")
            info["tensor_name_sample"] = names[:12] + (["..."] if len(names) > 12 else [])
            info["tensor_names_head"] = names[:8]
            info["tensor_names_tail"] = names[-8:]
            if not info["size_matches_header"]:
                errors.append(f"{rel} size {info['file_size']} != header expected {info['size_expected']}")
            if info["n_tensors"] < 1:
                errors.append(f"{rel} has no tensors")
            st_headers[rel] = info
        except Exception as e:
            errors.append(f"safetensors {rel}: {e}")
            st_headers[rel] = {"error": str(e)}
    report["safetensors_headers"] = st_headers

    # Compare names/sizes with native successful 005000 layout (same policy class)
    ref_cmp = {"ref": str(REF), "present": REF.is_dir()}
    if REF.is_dir():
        rel_cmp = {}
        for rel in EXPECTED_RELPATHS + st_paths:
            a = CKPT / rel
            b = REF / rel
            rel_cmp[rel] = {
                "both_exist": a.is_file() and b.is_file(),
                "size_new": a.stat().st_size if a.is_file() else None,
                "size_ref": b.stat().st_size if b.is_file() else None,
                "size_equal": (a.is_file() and b.is_file() and a.stat().st_size == b.stat().st_size),
            }
        # tensor name set compare for model / optimizer / rng / processors
        name_cmp = {}
        for rel in st_paths:
            try:
                a = parse_safetensors_header(CKPT / rel)
                b = parse_safetensors_header(REF / rel)
                sa, sb = set(a["tensor_names"]), set(b["tensor_names"])
                name_cmp[rel] = {
                    "n_new": len(sa),
                    "n_ref": len(sb),
                    "names_equal": sa == sb,
                    "only_new": sorted(sa - sb)[:20],
                    "only_ref": sorted(sb - sa)[:20],
                    "size_equal": a["file_size"] == b["file_size"],
                    "dtype_counts_new": a["dtype_counts"],
                    "dtype_counts_ref": b["dtype_counts"],
                }
                if sa != sb:
                    errors.append(f"tensor name set differs from ref 005000 in {rel}")
            except Exception as e:
                name_cmp[rel] = {"error": str(e)}
                errors.append(f"ref compare {rel}: {e}")
        ref_cmp["files"] = rel_cmp
        ref_cmp["tensors"] = name_cmp
        notes.append("Layout and safetensors tensor-name sets compared to pi05_real_noframe_136_20k/checkpoints/005000 (native format).")
        # Also compare against this run's kept 001000 when verifying a later ckpt.
        local_prev = RUN / "checkpoints" / "001000"
        if CKPT.resolve() != local_prev.resolve() and local_prev.is_dir():
            local_cmp = {}
            for rel in st_paths:
                try:
                    a = parse_safetensors_header(CKPT / rel)
                    b = parse_safetensors_header(local_prev / rel)
                    sa, sb = set(a["tensor_names"]), set(b["tensor_names"])
                    local_cmp[rel] = {
                        "n_new": len(sa),
                        "n_prev": len(sb),
                        "names_equal": sa == sb,
                        "size_equal": a["file_size"] == b["file_size"],
                    }
                    if sa != sb:
                        errors.append(f"tensor name set differs from this run 001000 in {rel}")
                except Exception as e:
                    local_cmp[rel] = {"error": str(e)}
                    errors.append(f"001000 compare {rel}: {e}")
            report["compare_to_run_001000"] = local_cmp
            notes.append("Safetensors tensor-name sets also compared to this run's kept 001000.")
    else:
        notes.append("reference checkpoint 005000 not found; skipped name-set compare")
    report["native_format_compare"] = ref_cmp

    # disk space / future 5k keeps
    disk = disk_free(Path("/mnt/disk2"))
    report["disk2"] = disk
    remaining = [f"{s:06d}" for s in (20000, 25000, 30000)]
    n_future = len(remaining)
    need = report.get("ckpt_du_bytes") or 0
    report["future_keep_all_5k"] = {
        "save_freq": 5000,
        "early_1000_present": (RUN / "checkpoints" / "001000").is_dir(),
        "already_present": [p.name for p in sorted((RUN / "checkpoints").iterdir()) if p.is_dir()],
        "remaining_planned": remaining,
        "approx_bytes_each": need,
        "approx_bytes_remaining_6": need * n_future,
        "disk2_avail_bytes": disk["avail_bytes"],
        "space_enough_for_remaining": disk["avail_bytes"] > need * n_future * 1.2,
        "keep_policy": "keep all; no keep_last_n configured in this run",
    }
    if not report["future_keep_all_5k"]["space_enough_for_remaining"]:
        errors.append("disk2 may not have enough space to keep all remaining 5k checkpoints")

    # current step / loss from log (structure report context, not a substitute for the ckpt check)
    current = {}
    if LOG.is_file():
        text = LOG.read_text(encoding="utf-8", errors="replace")
        recs = parse_log_steps(text)
        current["n_log_points"] = len(recs)
        if recs:
            current["latest"] = recs[-1]
            current["at_or_after_1000"] = [r for r in recs if r["step"] == 1000]
            current["checkpoint_log_lines"] = [
                ln.strip() for ln in text.splitlines() if "Checkpoint policy after step" in ln
            ]
            current["window_means_5"] = window_means(recs, 5)
            current["any_nonfinite_loss"] = any(not r["finite_loss"] for r in recs)
        else:
            errors.append("no step/loss lines parsed from train log")
        if f"Checkpoint policy after step {STEP}" not in text:
            notes.append(f"did not find 'Checkpoint policy after step {STEP}' in the log (ckpt files may still exist)")
    else:
        notes.append(f"train log missing: {LOG}")
    report["current_train_log"] = current

    report["ok"] = not errors
    report["resume_restore_tested"] = False
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
    report["verify_json"] = str(OUT)
    print(json.dumps({
        "ok": report["ok"],
        "resume_restore_tested": False,
        "errors": errors,
        "notes": notes,
        "training_step": jsons.get("training_step"),
        "scheduler_last_epoch": (jsons.get("scheduler_state") or {}).get("last_epoch"),
        "scheduler__last_lr": (jsons.get("scheduler_state") or {}).get("_last_lr"),
        "optimizer_groups": jsons.get("optimizer_param_groups"),
        "save_freq": (jsons.get("train_config") or {}).get("save_freq"),
        "save_checkpoint": (jsons.get("train_config") or {}).get("save_checkpoint"),
        "keep_like_fields": (jsons.get("train_config") or {}).get("keep_like_fields"),
        "last_symlink": last,
        "ckpt_du_gib": report["ckpt_du_gib"],
        "model_n_tensors": (st_headers.get("pretrained_model/model.safetensors") or {}).get("n_tensors"),
        "model_size_ok": (st_headers.get("pretrained_model/model.safetensors") or {}).get("size_matches_header"),
        "optim_n_tensors": (st_headers.get("training_state/optimizer_state.safetensors") or {}).get("n_tensors"),
        "optim_size_ok": (st_headers.get("training_state/optimizer_state.safetensors") or {}).get("size_matches_header"),
        "rng_n_tensors": (st_headers.get("training_state/rng_state.safetensors") or {}).get("n_tensors"),
        "disk2_avail_gib": disk["avail_gib"],
        "space_enough": report["future_keep_all_5k"]["space_enough_for_remaining"],
        "current_step": (current.get("latest") or {}).get("step"),
        "current_loss": (current.get("latest") or {}).get("loss"),
        "current_time": (current.get("latest") or {}).get("time"),
        "ckpt_log_lines": current.get("checkpoint_log_lines"),
        "window_means_5": current.get("window_means_5"),
        "any_nonfinite_loss": current.get("any_nonfinite_loss"),
        "verify_json": str(OUT),
        "ref_tensor_equal": {
            k: v.get("names_equal") for k, v in (ref_cmp.get("tensors") or {}).items() if isinstance(v, dict)
        },
    }, indent=2, ensure_ascii=False, default=str))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
