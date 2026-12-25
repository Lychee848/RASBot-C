#!/usr/bin/env python3
"""Generate msprobe (mindstudio-probe) JSON configs for Phase M (M0-M2).

Generates:
  - config_scan_golden.json   (Stage-1 lightweight statistics+md5, golden card)
  - config_scan_golden2.json  (M0 healthy-card self-control for determinism check)
  - config_scan_target.json   (Stage-1 lightweight statistics+md5, target card)
  - config_tensor_golden.json (Stage-2 narrow-scope tensor dump, golden card)
  - config_tensor_target.json (Stage-2 narrow-scope tensor dump, target card)

Usage:
  python gen_msprobe_configs.py --out-root /abs/workdir --steps 12 \
      --tensor-list '["linear.24","linear.17"]'
  python gen_msprobe_configs.py --out-root /abs/workdir --steps 12 \
      --ranks '[0,2]' --scan-list '["linear","matmul","bmm"]' --tensor-list '["matmul"]'
"""
import argparse
import json
import os


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description="Generate msprobe configs for Phase M.")
    ap.add_argument("--out-root", required=True, help="Absolute workdir for dumps")
    ap.add_argument("--steps", type=int, default=12, help="Number of steps [0..steps-1]")
    ap.add_argument("--level", default="L1", choices=["L0", "L1", "L2", "mix", "debug"])
    ap.add_argument("--ranks", default="[]", help="JSON list of ranks to dump (empty=all)")
    ap.add_argument("--scan-list", default="[]", help="JSON list of API substrings for scan")
    ap.add_argument("--tensor-list", default='[".backward"]',
                    help="JSON list of API substrings for narrow tensor forensic dump")
    ap.add_argument("--data-mode", default='["all"]',
                    help='JSON list for data_mode, e.g. ["all"] or ["output"]')
    ap.add_argument("--scan-summary", default="md5", choices=["md5", "statistics", "xor"])
    args = ap.parse_args()

    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)
    steps = list(range(args.steps))
    ranks = json.loads(args.ranks)
    scan_list = json.loads(args.scan_list)
    tensor_list = json.loads(args.tensor_list)
    data_mode = json.loads(args.data_mode)

    for tag in ("golden", "golden2", "target"):
        write_json(os.path.join(out_root, f"config_scan_{tag}.json"), {
            "task": "statistics",
            "dump_path": os.path.join(out_root, f"scan_{tag}"),
            "rank": ranks,
            "step": steps,
            "level": args.level,
            "async_dump": False,
            "statistics": {
                "scope": [],
                "list": scan_list,
                "data_mode": data_mode,
                "summary_mode": args.scan_summary,
            },
        })

    for tag in ("golden", "target"):
        write_json(os.path.join(out_root, f"config_tensor_{tag}.json"), {
            "task": "tensor",
            "dump_path": os.path.join(out_root, f"tns_{tag}"),
            "rank": ranks,
            "step": steps,
            "level": args.level,
            "async_dump": False,
            "tensor": {
                "scope": [],
                "list": tensor_list,
                "data_mode": data_mode,
            },
        })


if __name__ == "__main__":
    main()
