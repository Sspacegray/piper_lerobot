#!/usr/bin/env python3
"""SHA256 manifest of a LeRobot v3 dataset (meta, parquet, mp4 only). No credentials."""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

INCLUDE_SUFFIXES = {".json", ".parquet", ".mp4"}
# hashes of these paths are required for a complete export
REQUIRED_REL_PREFIXES = ("meta/", "data/", "videos/")


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("_") or "/tmp" in rel or rel.startswith("images/"):
            continue
        if p.suffix.lower() in INCLUDE_SUFFIXES or rel.startswith("meta/"):
            yield p, rel


def sha256_file(path: Path, buf=1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"dataset root missing: {root}")
    recs = []
    for p, rel in iter_files(root):
        recs.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        print(f"{recs[-1]['sha256']}  {rel}  {recs[-1]['bytes']}", flush=True)
    kinds = {"meta": 0, "data": 0, "videos": 0, "other": 0}
    for r in recs:
        if r["path"].startswith("meta/"):
            kinds["meta"] += 1
        elif r["path"].startswith("data/") and r["path"].endswith(".parquet"):
            kinds["data"] += 1
        elif r["path"].startswith("videos/") and r["path"].endswith(".mp4"):
            kinds["videos"] += 1
        else:
            kinds["other"] += 1
    out = {
        "root": str(root),
        "n_files": len(recs),
        "counts": kinds,
        "files": recs,
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    if kinds["meta"] < 1 or kinds["data"] < 1 or kinds["videos"] < 1:
        print(json.dumps({"ok": False, "reason": "incomplete_tree", "counts": kinds}))
        sys.exit(2)
    print(json.dumps({"ok": True, "out": a.out, "counts": kinds, "n_files": len(recs)}))


if __name__ == "__main__":
    main()
