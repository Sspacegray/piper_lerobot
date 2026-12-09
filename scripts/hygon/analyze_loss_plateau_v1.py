#!/usr/bin/env python3
"""Read-only loss-curve and metadata analysis. No GPU, no training changes."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

STEP_RE = re.compile(r"step:(\S+)")
LOSS_RE = re.compile(r"loss:([0-9.eE+-]+)")
GRDN_RE = re.compile(r"grdn:([0-9.eE+-]+)")
LR_RE = re.compile(r"lr:([0-9.eE+-]+)")
SMPL_RE = re.compile(r"smpl:(\S+)")
EP_RE = re.compile(r"\bep:(\S+)")
EPCH_RE = re.compile(r"epch:([0-9.eE+-]+)")
TS_RE = re.compile(r"INFO (20\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def parse_log(path: Path, log_freq: int = 50) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        if "step:" not in line or "loss:" not in line:
            continue
        sm, lm = STEP_RE.search(line), LOSS_RE.search(line)
        if not sm or not lm:
            continue
        rec = {
            "printed": sm.group(1).rstrip(","),
            "loss": float(lm.group(1)),
            "grdn": float(GRDN_RE.search(line).group(1)) if GRDN_RE.search(line) else None,
            "lr": float(LR_RE.search(line).group(1)) if LR_RE.search(line) else None,
            "smpl": SMPL_RE.search(line).group(1) if SMPL_RE.search(line) else None,
            "ep": EP_RE.search(line).group(1) if EP_RE.search(line) else None,
            "epch_logged": float(EPCH_RE.search(line).group(1)) if EPCH_RE.search(line) else None,
            "time": TS_RE.search(line).group(1) if TS_RE.search(line) else None,
        }
        rows.append(rec)
    for i, rec in enumerate(rows):
        tok = rec["printed"]
        rec["step"] = int(tok) if tok.isdigit() else (i + 1) * log_freq
    return rows


def stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    xs = sorted(vals)
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / n
    return {
        "n": n,
        "mean": round(mean, 5),
        "median": round(median(xs), 5),
        "min": round(xs[0], 5),
        "max": round(xs[-1], 5),
        "p10": round(xs[max(0, int(0.1 * (n - 1)))], 5),
        "p90": round(xs[min(n - 1, int(0.9 * (n - 1)))], 5),
        "std": round(math.sqrt(var), 5),
        "range": round(xs[-1] - xs[0], 5),
        "first": round(vals[0], 5),
        "last": round(vals[-1], 5),
        "rel_drop_from_interval_mean_vs_prev": None,
    }


def interval(rows, lo, hi, key="loss"):
    vals = [r[key] for r in rows if lo < r["step"] <= hi and r.get(key) is not None]
    out = {"lo": lo, "hi": hi, **stats(vals)}
    return out


def main():
    cur_log = Path("/mnt/disk2/piper_lerobot/outputs/logs/pi05_real_all_mcap_20261119_base_30k_v1.train.log")
    rows = parse_log(cur_log)
    nframes, neps, eff_bs = 279328, 333, 32
    # Logged samples use MetricsTracker.step: _batch_size already 32, times num_processes again => 128
    logged_per_step = 128
    true_per_step = 32
    for r in rows:
        r["epoch_true"] = r["step"] * true_per_step / nframes
        r["epoch_if_logged_correct"] = r["step"] * logged_per_step / nframes

    bands = [(0, 1000), (1000, 3000), (3000, 5000), (5000, 7000), (7000, 9000), (9000, 10000)]
    loss_bands = [interval(rows, a, b, "loss") for a, b in bands]
    grdn_bands = [interval(rows, a, b, "grdn") for a, b in bands]
    lr_bands = [interval(rows, a, b, "lr") for a, b in bands]
    # relative drop between consecutive band means
    for i, b in enumerate(loss_bands):
        if i == 0 or not loss_bands[i - 1].get("mean") or not b.get("mean"):
            continue
        prev = loss_bands[i - 1]["mean"]
        b["abs_drop_vs_prev_mean"] = round(prev - b["mean"], 5)
        b["rel_drop_vs_prev_mean"] = round((prev - b["mean"]) / prev, 4) if prev else None
        # noise: std / mean
        b["cv"] = round(b["std"] / b["mean"], 4) if b.get("mean") else None
        b["std_vs_abs_drop"] = (
            None if b["abs_drop_vs_prev_mean"] is None else round(b["std"] / abs(b["abs_drop_vs_prev_mean"] + 1e-12), 3)
        )

    latest = rows[-1] if rows else {}
    # last 4 windows of 5 points (as earlier reports)
    last20 = [r["loss"] for r in rows[-20:]]
    win = []
    xs = [r["loss"] for r in rows]
    i = len(xs)
    groups = []
    while i - 5 >= 0 and len(groups) < 4:
        groups.append(xs[i - 5 : i])
        i -= 5
    groups.reverse()
    for g in groups:
        win.append({"mean": round(sum(g) / len(g), 5), "min": min(g), "max": max(g), "vals": g})

    # 136 20k from scratch (comparable start; 30k is a resume from 20k)
    old = parse_log(Path("/mnt/disk2/piper_lerobot/outputs/logs/pi05_real_noframe_136_20k.train.log"))
    old_frames, old_eps = 100719, 136
    for r in old:
        r["epoch_true"] = r["step"] * 32 / old_frames
    old_bands = [interval(old, a, b, "loss") for a, b in bands]

    def band_at_epoch(rs, e0, e1, epoch_key="epoch_true"):
        vals = [r["loss"] for r in rs if e0 < r[epoch_key] <= e1]
        return {"e0": e0, "e1": e1, **stats(vals)}

    epoch_bands = {
        "new": [band_at_epoch(rows, a, b) for a, b in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.15)]],
        "old136": [band_at_epoch(old, a, b) for a, b in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.15), (1.15, 2.0), (2.0, 3.0)]],
    }

    # nearest old step to this run's latest true epoch
    target_epoch = latest.get("epoch_true")
    old_near = min(old, key=lambda r: abs(r["epoch_true"] - target_epoch)) if old and target_epoch else None

    out = {
        "n_points": len(rows),
        "latest": {k: latest.get(k) for k in ("time", "step", "loss", "grdn", "lr", "smpl", "ep", "epch_logged", "epoch_true")},
        "loss_bands_by_step": loss_bands,
        "grdn_bands_by_step": grdn_bands,
        "lr_bands_by_step": lr_bands,
        "recent_windows_5": win,
        "any_nonfinite": any(not math.isfinite(r["loss"]) for r in rows),
        "old136_20k": {
            "n_points": len(old),
            "latest": {k: old[-1].get(k) for k in ("time", "step", "loss", "grdn", "lr", "epoch_true")} if old else None,
            "loss_bands_by_step": old_bands,
            "epoch_match": {
                "new_latest_epoch_true": target_epoch,
                "old_nearest_step": (old_near or {}).get("step"),
                "old_nearest_epoch_true": (old_near or {}).get("epoch_true"),
                "old_nearest_loss": (old_near or {}).get("loss"),
                "old_nearest_time": (old_near or {}).get("time"),
            },
        },
        "epoch_bands": epoch_bands,
        "batch_accounting": {
            "startup_effective_bs_logged": "8 x 4 = 32",
            "true_samples_per_step": 32,
            "logged_samples_per_step_due_to_tracker_double_mult": 128,
            "true_epoch_at_latest": latest.get("epoch_true"),
            "logged_epch_at_latest": latest.get("epch_logged"),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
