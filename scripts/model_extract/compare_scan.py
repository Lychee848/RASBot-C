#!/usr/bin/env python3
"""Phase M1 (single-card): batch `msprobe compare` across steps (target vs golden
md5/statistics dumps), filter calibrated noise-floor entries, and report the
FIRST SCENE / FIRST OPERATOR candidate.

NOTE: `msprobe compare -tp/-gp` must point at the `stepN` directory (containing
exactly one `proc<PID>` directory), NOT the dump root.

Usage:
  python compare_scan.py --target scan_target --golden scan_golden \
      --out scan_cmp --steps 12 --exclude cross_entropy
"""
import argparse
import csv
import glob
import os
import subprocess
import sys


def compare_one(target_step, golden_step, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cmd = ["msprobe", "compare", "-tp", target_step, "-gp", golden_step, "-o", out_dir]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    csvs = sorted(glob.glob(os.path.join(out_dir, "compare_result_*.csv")))
    if not csvs:
        err = (r.stderr.strip()[-300:] + " " + r.stdout.strip()[-300:]).strip()
        return None, err or f"exit={r.returncode}"
    return csvs[-1], None


def main():
    ap = argparse.ArgumentParser(description="Batch msprobe compare across training steps.")
    ap.add_argument("--target", required=True, help="Target scan dump root")
    ap.add_argument("--golden", required=True, help="Golden scan dump root")
    ap.add_argument("--out", required=True, help="Output directory for compare CSVs")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Substrings of noise-floor APIs to exclude (e.g. cross_entropy)")
    args = ap.parse_args()

    first_scene = None
    for s in range(args.steps):
        csv_path, err = compare_one(
            os.path.join(args.target, f"step{s}"),
            os.path.join(args.golden, f"step{s}"),
            os.path.join(args.out, f"step{s}"),
        )
        if csv_path is None:
            print(f"step{s}: COMPARE FAILED: {err}")
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        raw_diffs = [r for r in rows if r.get("Result") not in ("pass",)]
        diffs = [
            r for r in raw_diffs
            if not any(ex in (r.get("NPU Name") or "") for ex in args.exclude)
        ]
        excl_n = len(raw_diffs) - len(diffs)
        note = f" (excluded_noise={excl_n})" if excl_n else ""
        print(f"step{s}: rows={len(rows)} DIFF={len(diffs)}{note}")
        for r in diffs[:8]:
            print(
                f"    {r.get('NPU Name')} | {r.get('Result')} | "
                f"{(r.get('Err_message') or '')[:100]}"
            )
        if diffs and first_scene is None:
            r = diffs[0]
            first_scene = (
                s,
                r.get("NPU Name"),
                r.get("NPU Dtype"),
                r.get("NPU Tensor Shape"),
            )

    print()
    if first_scene:
        print(
            f"=== FIRST SCENE: step {first_scene[0]}, api {first_scene[1]}, "
            f"dtype {first_scene[2]}, shape {first_scene[3]} ==="
        )
        print(
            "Next (M2): verify input md5 matches golden, attribute to primitive op (M2a), "
            "then run narrow-scope tensor forensic dump (M2b)."
        )
    else:
        print(
            "No non-excluded divergence found. If this was a healthy self-control, "
            "determinism holds; if target vs golden, rerun or widen steps (stochastic firing)."
        )
    sys.exit(0 if first_scene else 1)


if __name__ == "__main__":
    main()
