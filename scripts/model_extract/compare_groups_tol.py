#!/usr/bin/env python3
"""Phase M1 (cross-replica-group distributed: sharded DDP / TPxPP):
Tolerance-based rank-pair compare over msprobe statistics/md5 dump.json files.

Why tolerance instead of bitwise md5:
  Cross-run distributed training has tiny comm/optimizer-layer ULP nondeterminism
  (weights diverge at ~1e-6 from step1 even when isolated allreduce is bitwise
  deterministic). Hardware SDC writes fault-scale corruption (e.g. O(1) garbage
  into ~1e-4 grads -> relative Norm drift ~1.0), 5-6 orders of magnitude above
  the noise floor.

Workflow:
  1. Run TWO healthy replica groups first to measure the noise floor (`max_drift`).
  2. Set `--thresh` 3-4 orders above that floor (e.g. 1e-2).
  3. Compare suspect group (`--rootA`) vs healthy group (`--rootB`) rank-by-rank.

Usage:
  python compare_groups_tol.py --rootA groupA_scan --rootB groupB_scan \
      --steps 12 --ranks 0 1 2 3 --thresh 1e-2
"""
import argparse
import glob
import json
import os


def load_dump(root, step, rank):
    pattern = os.path.join(root, f"step{step}", f"rank{rank}", "dump.json")
    fs = glob.glob(pattern)
    if not fs:
        # Fallback for single-card proc* layout
        fs = glob.glob(os.path.join(root, f"step{step}", "proc*", "dump.json"))
    if not fs:
        return {}
    with open(fs[0], "r", encoding="utf-8") as f:
        return json.load(f).get("data", {})


def iter_entries(data):
    for api, v in data.items():
        if not isinstance(v, dict):
            continue
        for io_key in ("input", "output", "input_args"):
            items = v.get(io_key) or []
            if not isinstance(items, list):
                continue
            for i, t in enumerate(items):
                if isinstance(t, dict) and ("Norm" in t or "Max" in t):
                    yield api, io_key, i, t


def rel_drift(ta, tb):
    for key in ("Norm", "Max"):
        va, vb = ta.get(key), tb.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            denom = max(abs(va), abs(vb), 1e-30)
            return abs(va - vb) / denom, key
    return None, None


def main():
    ap = argparse.ArgumentParser(description="Tolerance compare for cross-group distributed dumps.")
    ap.add_argument("--rootA", required=True, help="Dump root of suspect group (or healthy run A)")
    ap.add_argument("--rootB", required=True, help="Dump root of golden group (or healthy run B)")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--ranks", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--thresh", type=float, default=1e-2,
                    help="Relative Norm/Max drift threshold (set 3-4 orders above noise floor)")
    ap.add_argument("--exclude", nargs="*", default=["cross_entropy"],
                    help="Noise-floor API substrings to exclude")
    args = ap.parse_args()

    first_scene = {}
    max_below_thresh = {r: 0.0 for r in args.ranks}

    for s in range(args.steps):
        parts = [f"step{s}:"]
        for r in args.ranks:
            da = load_dump(args.rootA, s, r)
            db = load_dump(args.rootB, s, r)
            if not da or not db:
                parts.append(f"pair{r}=MISSING")
                continue
            bmap = {(api, io_k, i): t for api, io_k, i, t in iter_entries(db)}
            hits = []
            for api, io_k, i, ta in iter_entries(da):
                if any(ex in api for ex in args.exclude):
                    continue
                tb = bmap.get((api, io_k, i))
                if tb is None:
                    continue
                drift, metric = rel_drift(ta, tb)
                if drift is None:
                    continue
                if drift > args.thresh:
                    hits.append((drift, metric, f"{api}.{io_k}.{i}"))
                elif drift > max_below_thresh[r]:
                    max_below_thresh[r] = drift
            hits.sort(reverse=True)
            parts.append(f"pair{r}={len(hits)}")
            if hits and r not in first_scene:
                first_scene[r] = (s, hits[0])
        print(" ".join(parts), flush=True)

    print()
    for r in args.ranks:
        floor_note = f"max_sub_thresh={max_below_thresh[r]:.3g}"
        if r in first_scene:
            s, (drift, metric, name) = first_scene[r]
            print(
                f"pair{r}: FIRST drift>{args.thresh:g} at step{s}: {name} "
                f"({metric} rel drift {drift:.3g}; {floor_note})"
            )
        else:
            print(f"pair{r}: clean (no drift>{args.thresh:g} in {args.steps} steps; {floor_note})")


if __name__ == "__main__":
    main()
