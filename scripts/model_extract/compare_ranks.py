#!/usr/bin/env python3
"""Phase M1 (same-data DDP): cross-rank per-step bitwise md5 compare.

With identical batch + init across ranks (diagnostic mode), all ranks must be
bit-identical; the diverging rank identifies the faulty card and its earliest
non-noise diff is the First Scene candidate.

Automatically builds the `proc0 -> .../stepN/rankK` symlink view required by
`msprobe compare` (multi-rank dumps omit the `proc*` subdirectory).

Usage:
  python compare_ranks.py --root ddp_scan --steps 12 --ref 0 --ranks 1 2 3 \
      --exclude cross_entropy
"""
import argparse
import csv
import glob
import os
import subprocess
import tempfile


def ensure_proc_view(root, view_dir, steps, ranks):
    abs_root = os.path.abspath(root)
    for s in range(steps):
        for r in ranks:
            src = os.path.join(abs_root, f"step{s}", f"rank{r}")
            if not os.path.isdir(src):
                continue
            dst_parent = os.path.join(view_dir, f"step{s}", f"rank{r}")
            os.makedirs(dst_parent, exist_ok=True)
            link = os.path.join(dst_parent, "proc0")
            if os.path.islink(link) or os.path.exists(link):
                os.unlink(link)
            os.symlink(src, link)


def main():
    ap = argparse.ArgumentParser(description="Cross-rank md5 compare for same-data DDP.")
    ap.add_argument("--root", required=True, help="DDP scan dump root (contains stepN/rankK)")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--ref", type=int, default=0, help="Reference healthy rank")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3],
                    help="Ranks to compare against --ref")
    ap.add_argument("--view-dir", default=None,
                    help="Optional persistent symlink view dir (defaults to temp dir)")
    ap.add_argument("--exclude", nargs="*", default=["cross_entropy"],
                    help="Noise-floor API substrings to exclude")
    args = ap.parse_args()

    all_ranks = sorted(set([args.ref] + args.ranks))
    tmp_ctx = tempfile.TemporaryDirectory(prefix="msprobe_ddp_view_") if not args.view_dir else None
    view_dir = args.view_dir or tmp_ctx.name

    try:
        ensure_proc_view(args.root, view_dir, args.steps, all_ranks)
        first_scene = {}
        for s in range(args.steps):
            parts = [f"step{s}:"]
            for r in args.ranks:
                out = os.path.join(args.root, f"cmp_r{r}_step{s}")
                os.makedirs(out, exist_ok=True)
                cmd = [
                    "msprobe", "compare",
                    "-tp", os.path.join(view_dir, f"step{s}", f"rank{r}"),
                    "-gp", os.path.join(view_dir, f"step{s}", f"rank{args.ref}"),
                    "-o", out,
                ]
                subprocess.run(cmd, capture_output=True, timeout=600)
                csvs = sorted(glob.glob(os.path.join(out, "compare_result_*.csv")))
                if not csvs:
                    parts.append(f"rank{r}=CMP_FAIL")
                    continue
                with open(csvs[-1], "r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                diffs = [
                    x for x in rows
                    if x.get("Result") not in ("pass",)
                    and not any(ex in (x.get("NPU Name") or "") for ex in args.exclude)
                ]
                parts.append(f"rank{r}={len(diffs)}diff")
                if diffs and r not in first_scene:
                    first_scene[r] = (s, diffs[0].get("NPU Name"))
            print(" ".join(parts), flush=True)

        print()
        for r in args.ranks:
            if r in first_scene:
                s, name = first_scene[r]
                print(f"rank{r}: FIRST DIVERGENCE at step{s}, op {name}  <-- suspect rank")
            else:
                print(f"rank{r}: clean (bit-identical to rank{args.ref})")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
