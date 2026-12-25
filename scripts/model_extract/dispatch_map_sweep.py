#!/usr/bin/env python3
"""Phase M4: Kernel dispatch map builder for Ascend CANN matmul/mm kernels.

Binary kernel selection (e.g. MatMulV2 vs MatMulV3) depends ONLY on static
metadata (M, K, N, dtype, format, transpose, SoC, CANN version) — NOT on
tensor numeric values or runtime load. Thus a single ~1-minute `randn` sweep
under `msprof` maps the full dispatch surface for the installed CANN version.

Usage:
  # Step 1: Run sweep under msprof
  msprof --application="python dispatch_map_sweep.py --device 0 --dtype bf16" \
         --output=./prof_sweep

  # Step 2: Parse op_summary_*.csv into a dispatch map JSON
  python dispatch_map_sweep.py --parse-prof ./prof_sweep \
         --dtype bf16 --out dispatch_map_bf16_mm.json
"""
import argparse
import csv
import glob
import json
import os


DEFAULT_MS = [1024, 2048, 4096, 8192]
DEFAULT_KS = [1024, 2048, 4096, 8192]
DEFAULT_NS = [1024, 2048, 3072, 4096]


def parse_int_list(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def run_sweep(device_id, dtype_name, ms, ks, ns):
    import torch
    import torch_npu  # noqa: F401

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[dtype_name]
    dev = torch.device(f"npu:{device_id}")
    torch.npu.set_device(dev)

    manifest = []
    for m in ms:
        for k in ks:
            for n in ns:
                a = (torch.randn(m, k) * 0.1).to(dtype).to(dev)
                b = (torch.randn(k, n) * 0.1).to(dtype).to(dev)
                _ = torch.mm(a, b)  # NN
                manifest.append(f"{m},{k},{n},NN")
                at = (torch.randn(k, m) * 0.1).to(dtype).to(dev).t()
                _ = torch.mm(at, b)  # TN view
                manifest.append(f"{m},{k},{n},TN")
    torch.npu.synchronize()
    print(f"sweep done: {len(manifest)} mm launches ({dtype_name}) on npu:{device_id}")


def parse_prof(prof_dir, ms, ks, ns, out_path):
    csvs = sorted(glob.glob(os.path.join(prof_dir, "**", "op_summary_*.csv"), recursive=True))
    if not csvs:
        raise FileNotFoundError(f"No op_summary_*.csv found under {prof_dir}")

    mm_rows = []
    with open(csvs[-1], "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            op_name = row.get("Op Name") or row.get("OP Name") or ""
            op_type = row.get("OP Type") or row.get("Op Type") or ""
            if "MatMul" in op_name or "MatMul" in op_type or "aclnnMm" in op_name:
                mm_rows.append((op_name, op_type, row.get("Input Shapes", "")))

    expected_keys = []
    for m in ms:
        for k in ks:
            for n in ns:
                expected_keys.append(f"{m},{k},{n},NN")
                expected_keys.append(f"{m},{k},{n},TN")

    # Align sequentially if count matches; otherwise key by observed shapes
    dispatch = {}
    if len(mm_rows) == len(expected_keys):
        for key, (op_name, _op_type, _shapes) in zip(expected_keys, mm_rows):
            dispatch[key] = op_name
    else:
        for idx, (op_name, op_type, shapes) in enumerate(mm_rows):
            dispatch[f"{idx:03d}|{shapes}"] = f"{op_type}:{op_name}"
        print(
            f"WARNING: observed {len(mm_rows)} MatMul rows vs {len(expected_keys)} expected "
            f"launches; keyed output by index|InputShapes instead."
        )

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dispatch, f, indent=2)
        print(f"wrote {out_path} ({len(dispatch)} entries from {csvs[-1]})")
    else:
        print(json.dumps(dispatch, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Build CANN matmul kernel dispatch map via msprof.")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--ms", default=",".join(map(str, DEFAULT_MS)))
    ap.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    ap.add_argument("--ns", default=",".join(map(str, DEFAULT_NS)))
    ap.add_argument("--parse-prof", default=None,
                    help="Parse an existing msprof output dir instead of running sweep")
    ap.add_argument("--out", default=None, help="Output JSON path when using --parse-prof")
    args = ap.parse_args()

    ms = parse_int_list(args.ms)
    ks = parse_int_list(args.ks)
    ns = parse_int_list(args.ns)

    if args.parse_prof:
        parse_prof(args.parse_prof, ms, ks, ns, args.out)
    else:
        run_sweep(args.device, args.dtype, ms, ks, ns)


if __name__ == "__main__":
    main()
