#!/usr/bin/env python3
"""Re-hash a migrated LeRobot dataset and compare against the source hash file."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hash_dataset_v1 as hasher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--expected-hashes", required=True)
    ap.add_argument("--expect-episodes", type=int, default=333)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    expected = json.loads(Path(a.expected_hashes).read_text())
    exp_map = {r["path"]: r for r in expected["files"]}

    got = []
    for p, rel in hasher.iter_files(root):
        got.append({"path": rel, "bytes": p.stat().st_size, "sha256": hasher.sha256_file(p)})
    got_map = {r["path"]: r for r in got}

    missing = sorted(set(exp_map) - set(got_map))
    extra = sorted(set(got_map) - set(exp_map))
    mismatch = []
    for k in sorted(set(exp_map) & set(got_map)):
        e, g = exp_map[k], got_map[k]
        if e["sha256"] != g["sha256"] or e["bytes"] != g["bytes"]:
            mismatch.append({"path": k, "expected": e, "got": g})

    info_p = root / "meta" / "info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    errors = []
    if missing:
        errors.append(f"missing {len(missing)} e.g. {missing[:5]}")
    if extra:
        errors.append(f"extra {len(extra)} e.g. {extra[:5]}")
    if mismatch:
        errors.append(f"hash_mismatch {len(mismatch)} e.g. {[m['path'] for m in mismatch[:5]]}")
    if int(info.get("total_episodes") or -1) != a.expect_episodes:
        errors.append(f"total_episodes={info.get('total_episodes')} expected={a.expect_episodes}")
    out = {
        "ok": not errors,
        "root": str(root),
        "expected_n": len(exp_map),
        "got_n": len(got_map),
        "missing": missing,
        "extra": extra,
        "mismatch_n": len(mismatch),
        "mismatch": mismatch[:20],
        "info": {k: info.get(k) for k in ("codebase_version", "total_episodes", "total_frames", "fps")},
        "errors": errors,
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"ok": out["ok"], "errors": errors, "expected_n": len(exp_map), "got_n": len(got_map)}, indent=2))
    if errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
