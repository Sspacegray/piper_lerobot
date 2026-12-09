#!/usr/bin/env python3
"""Join inventory + convert report + optional dataset hashes into a source map.

Does not drop files. Convert drops (bad_rate / nearest-gap) stay in the record.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--convert-report", required=True)
    ap.add_argument("--hashes", default="")
    ap.add_argument("--dataset-root", default="")
    ap.add_argument("--reader-report", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-accepted", type=int, default=333)
    a = ap.parse_args()

    inv = json.loads(Path(a.inventory).read_text())
    recs = inv["records"] if isinstance(inv, dict) else inv
    by_name = {r["name"]: r for r in recs}
    report = json.loads(Path(a.convert_report).read_text())
    acc = [r for r in report if r.get("status") == "accepted"]
    rej = [r for r in report if r.get("status") == "rejected"]

    rows = []
    for r in report:
        src = by_name.get(r.get("file"), {})
        rows.append({
            "file": r.get("file"),
            "src_path": r.get("path") or (str(Path("/home/omah/datasets") / r["file"]) if r.get("file") else None),
            "batch": src.get("batch"),
            "src_bytes": src.get("bytes"),
            "src_mtime": src.get("mtime"),
            "src_dim": src.get("dim") or r.get("dim"),
            "status": r.get("status"),
            "reason": r.get("reason"),
            "episode_index": r.get("episode_index"),
            "frames": r.get("frames"),
            "candidates": r.get("candidates"),
            "dropped": r.get("dropped"),
            "bad_rate": r.get("bad_rate"),
            "qpos_hz": r.get("qpos_hz"),
            "src_hz": r.get("src_hz"),
            "observed_clock": r.get("observed_clock"),
            "duration_s": r.get("duration_s"),
            "max_offset_s": r.get("max_offset_s"),
            "convert_sec": r.get("sec"),
        })

    info = {}
    if a.dataset_root:
        ip = Path(a.dataset_root) / "meta" / "info.json"
        if ip.exists():
            info = json.loads(ip.read_text())

    hashes = None
    if a.hashes:
        hashes = json.loads(Path(a.hashes).read_text())

    reader = None
    if a.reader_report and Path(a.reader_report).exists():
        reader = json.loads(Path(a.reader_report).read_text())

    errors = []
    if len(acc) != a.expect_accepted:
        errors.append(f"accepted={len(acc)} expected={a.expect_accepted}")
    if rej:
        errors.append(f"rejected={len(rej)} files={[x.get('file') for x in rej]}")
    if info:
        if int(info.get("total_episodes") or -1) != len(acc):
            errors.append(f"info.total_episodes={info.get('total_episodes')} accepted={len(acc)}")
        acc_frames = sum(r.get("frames") or 0 for r in acc)
        if int(info.get("total_frames") or -1) != acc_frames:
            errors.append(f"info.total_frames={info.get('total_frames')} report_frames={acc_frames}")
    if reader is not None and not reader.get("ok"):
        errors.append(f"reader_not_ok errors={reader.get('errors')}")

    missing_inv = [r["file"] for r in report if r.get("file") not in by_name]
    if missing_inv:
        errors.append(f"convert files missing from inventory: {missing_inv[:10]}")
    inv_mcap = [r["name"] for r in recs]
    report_files = {r.get("file") for r in report}
    not_in_report = [n for n in inv_mcap if n not in report_files]
    # Only require the full inventory when this manifest is for the complete 333-file export.
    if not_in_report and a.expect_accepted == len(inv_mcap):
        errors.append(f"inventory MCAPs absent from convert report: {len(not_in_report)} e.g. {not_in_report[:5]}")
    elif not_in_report:
        # subset run (e.g. sample8): record omitted count, do not fail
        pass

    out = {
        "dataset": "set_the_plates_real_all_mcap_20261119_v1",
        "task": "set the plates",
        "fps": 10,
        "expect_accepted": a.expect_accepted,
        "accepted": len(acc),
        "rejected": len(rej),
        "frames": sum(r.get("frames") or 0 for r in acc),
        "dropped_frames": sum(r.get("dropped") or 0 for r in acc),
        "info": {k: info.get(k) for k in ("codebase_version", "robot_type", "total_episodes", "total_frames", "fps", "total_tasks") if info},
        "hashes_file": a.hashes or None,
        "hash_counts": (hashes or {}).get("counts"),
        "reader_ok": None if reader is None else bool(reader.get("ok")),
        "errors": errors,
        "ok": not errors,
        "episodes": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"ok": out["ok"], "accepted": out["accepted"], "rejected": out["rejected"], "frames": out["frames"], "errors": errors, "out": a.out}, indent=2))
    if errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
