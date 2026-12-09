#!/usr/bin/env python3
"""CPU-only parquet + manifest sampling. No video decode, no GPU."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

MAN = Path("/disk2/outputs/export_meta/set_the_plates_real_all_mcap_20261119_v1/manifest.json")
PARQ = Path("/disk2/datasets/set_the_plates_real_all_mcap_20261119_v1/data/chunk-000/file-000.parquet")


def summarize(x, p=(1, 50, 99)):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return {
        "n": int(x.size),
        "mean": float(np.round(x.mean(), 5)),
        "std": float(np.round(x.std(), 5)),
        "min": float(np.round(x.min(), 5)),
        "max": float(np.round(x.max(), 5)),
        **{f"p{k}": float(np.round(np.percentile(x, k), 5)) for k in p},
    }


def main():
    man = json.loads(MAN.read_text())
    eps = man["episodes"]
    dim_by_ep = {int(e["episode_index"]): int(e["src_dim"]) for e in eps}
    drops = [int(e.get("dropped") or 0) for e in eps]
    cands = [int(e.get("candidates") or 0) for e in eps]
    frames = [int(e.get("frames") or 0) for e in eps]
    batches = Counter(e.get("batch") for e in eps)
    # dates from mtime
    days = Counter((e.get("src_mtime") or "")[:10] for e in eps)
    dim_frames = Counter()
    dim_eps = Counter()
    dim_drops = Counter()
    for e in eps:
        d = int(e["src_dim"])
        dim_eps[d] += 1
        dim_frames[d] += int(e.get("frames") or 0)
        dim_drops[d] += int(e.get("dropped") or 0)
    bad = [float(e.get("bad_rate") or 0) for e in eps]
    hz = [float(e.get("qpos_hz") or 0) for e in eps if e.get("qpos_hz")]
    out = {
        "accepted": man.get("accepted"),
        "rejected": man.get("rejected"),
        "frames": man.get("frames"),
        "dropped_total": man.get("dropped_frames"),
        "dropped_sum_items": int(sum(drops)),
        "drop_per_ep": summarize(drops),
        "candidates_sum": int(sum(cands)),
        "drop_rate_global": (sum(drops) / sum(cands)) if sum(cands) else None,
        "bad_rate": summarize(bad),
        "qpos_hz": summarize(hz),
        "batches": dict(batches),
        "src_mtime_days": dict(days),
        "dim": {
            str(k): {"episodes": dim_eps[k], "frames": dim_frames[k], "dropped": dim_drops[k]}
            for k in sorted(dim_eps)
        },
    }

    # parquet
    table = pq.read_table(str(PARQ), columns=["episode_index", "frame_index", "observation.state", "action"])
    ep = table.column("episode_index").to_numpy()
    fr = table.column("frame_index").to_numpy()
    state = np.vstack(table.column("observation.state").to_pylist()).astype(np.float64)
    action = np.vstack(table.column("action").to_pylist()).astype(np.float64)
    n, d = action.shape
    out["parquet"] = {"rows": int(n), "action_dim": int(d), "unique_eps": int(len(set(ep.tolist())))}

    # overall ranges
    out["action_per_dim"] = [summarize(action[:, i]) for i in range(d)]
    out["state_per_dim"] = [summarize(state[:, i]) for i in range(d)]
    out["gripper"] = {
        "state": summarize(state[:, 6]),
        "action": summarize(action[:, 6]),
        "outside_0_1_state": int(np.sum((state[:, 6] < -1e-6) | (state[:, 6] > 1.0 + 1e-6))),
        "outside_0_1_action": int(np.sum((action[:, 6] < -1e-6) | (action[:, 6] > 1.0 + 1e-6))),
    }

    # lag: within-episode action[t] vs state[t] / state[t+1]
    def lag_stats():
        same, plus, minus = [], [], []
        # use a frame-stride sample of episodes but all frames (279k is fine)
        # group by episode
        order = np.argsort(ep, kind="mergesort")
        # stable so frame order within ep if file is already sorted; still sort frames
        se, ss, sa, sf = ep[order], state[order], action[order], fr[order]
        # split
        starts = np.flatnonzero(np.r_[True, se[1:] != se[:-1]])
        ends = np.r_[starts[1:], len(se)]
        for a, b in zip(starts, ends):
            st, ac, fi = ss[a:b], sa[a:b], sf[a:b]
            # sort by frame_index
            o = np.argsort(fi)
            st, ac = st[o], ac[o]
            if len(st) < 3:
                continue
            # MSE / MAE over all 7 dims
            same.append(np.mean((ac - st) ** 2))
            plus.append(np.mean((ac[:-1] - st[1:]) ** 2))
            minus.append(np.mean((ac[1:] - st[:-1]) ** 2))
        return {
            "mse_action_t_vs_state_t": summarize(same),
            "mse_action_t_vs_state_tplus1": summarize(plus),
            "mse_action_t_vs_state_tminus1": summarize(minus),
        }

    out["timing"] = lag_stats()

    # deltas / static / jumps, joints 0-5, gripper 6, 10Hz
    def motion(which="all", dim_filter=None):
        d_joint, d_grip, static_flags, jump_flags = [], [], [], []
        order = np.argsort(ep, kind="mergesort")
        se, sa, sf = ep[order], action[order], fr[order]
        starts = np.flatnonzero(np.r_[True, se[1:] != se[:-1]])
        ends = np.r_[starts[1:], len(se)]
        n_static = n_jump = n_tr = 0
        for a, b in zip(starts, ends):
            epid = int(se[a])
            if dim_filter is not None and dim_by_ep.get(epid) != dim_filter:
                continue
            ac, fi = sa[a:b], sf[a:b]
            o = np.argsort(fi)
            ac = ac[o]
            if len(ac) < 2:
                continue
            dj = np.linalg.norm(np.diff(ac[:, :6], axis=0), axis=1)
            dg = np.abs(np.diff(ac[:, 6], axis=0))
            # static: joint L2 < 1e-3 rad and gripper < 1e-3 (per 0.1s)
            st = (dj < 1e-3) & (dg < 1e-3)
            jp = (dj > 0.2) | (dg > 0.2)  # large 100ms jump
            n_static += int(st.sum())
            n_jump += int(jp.sum())
            n_tr += int(len(dj))
            d_joint.append(dj)
            d_grip.append(dg)
        if not d_joint:
            return None
        d_joint = np.concatenate(d_joint)
        d_grip = np.concatenate(d_grip)
        return {
            "transitions": int(n_tr),
            "static_frac_jointL2_lt_1e-3_and_grip_lt_1e-3": round(n_static / n_tr, 4) if n_tr else None,
            "jump_frac_jointL2_or_grip_gt_0.2": round(n_jump / n_tr, 4) if n_tr else None,
            "n_jumps": int(n_jump),
            "joint_L2_delta": summarize(d_joint),
            "grip_abs_delta": summarize(d_grip),
        }

    out["motion_all"] = motion()
    out["motion_src14"] = motion(dim_filter=14)
    out["motion_src7"] = motion(dim_filter=7)

    def dim_group(dim):
        mask = np.array([dim_by_ep.get(int(e), None) == dim for e in ep])
        if not mask.any():
            return None
        ac, st = action[mask], state[mask]
        return {
            "frames": int(mask.sum()),
            "action_mean": [float(np.round(x, 5)) for x in ac.mean(0)],
            "action_std": [float(np.round(x, 5)) for x in ac.std(0)],
            "action_min": [float(np.round(x, 5)) for x in ac.min(0)],
            "action_max": [float(np.round(x, 5)) for x in ac.max(0)],
            "gripper": summarize(ac[:, 6]),
        }

    out["by_src_dim"] = {"14": dim_group(14), "7": dim_group(7)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
