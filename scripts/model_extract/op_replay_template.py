#!/usr/bin/env python3
"""Phase M5: Tight-loop exact-operand replay & ablation template.

Demonstrates the mandatory M5 execution discipline:
  1. Exact-operand replay FIRST (load real dumped .pt tensors from M2), then
     replace ONE factor at a time (`--synth-a`, `--synth-b`, `--keep-b-zero-mask`)
     to separate essential trigger laws from incidental data properties.
  2. Validated golden: two consecutive raw-bit-identical runs (guards against
     flicker poisoning run 0 AND avoids FP-19 NPU `torch.equal` pitfalls).
  3. Tight loop with DEVICE-SIDE flag accumulation: ZERO per-call D2H sync inside
     the rep loop (per-call `torch.any(...).item()` drains the NPU queue,
     inflates kernel wall time, and suppresses firing).
  4. Reports firing rate, average wall-time per call (us), and last-dim mod-16
     fingerprint histogram for comparison against the M3 first-scene signature.

Usage:
  # 1. Exact replay of dumped M2 operands (e.g. Qwen3 grad_W = mm(act^T, grad_out))
  python op_replay_template.py --op mm --input-a act.pt --input-b grad_out.pt \
      --reshape-a -1,2048 --transpose-a --reshape-b -1,1024 --device 2 --reps 200

  # 2. One-factor ablation: replace A with synthetic Gaussian matching std(A)
  python op_replay_template.py --op mm --input-a act.pt --input-b grad_out.pt \
      --reshape-a -1,2048 --transpose-a --reshape-b -1,1024 --synth-a --device 2 --reps 200

  # 3. Healthy-card control
  python op_replay_template.py --op mm --input-a act.pt --input-b grad_out.pt \
      --reshape-a -1,2048 --transpose-a --reshape-b -1,1024 --device 0 --reps 200
"""
import argparse
import collections
import json
import time

import torch
import torch_npu  # noqa: F401


def parse_shape(spec):
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def raw_bit_neq_dev(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Device-side raw-bit inequality (avoids torch.equal FP-19 trap)."""
    es = a.element_size()
    view_dt = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}.get(es)
    if view_dt is not None:
        return a.contiguous().view(view_dt) != b.contiguous().view(view_dt)
    return a != b


def validated_golden(fn, max_tries=12):
    prev = None
    for tries in range(1, max_tries + 1):
        r = fn()
        if prev is not None:
            if not bool(raw_bit_neq_dev(prev, r).any().item()):
                return r, tries
        prev = r
    return prev, max_tries


def prep_tensor(path, reshape_spec, transpose, synth, keep_zero_mask, seed, dev):
    t = torch.load(path, map_location="cpu", weights_only=False)
    if reshape_spec:
        t = t.reshape(*parse_shape(reshape_spec))
    if transpose:
        t = t.transpose(-2, -1)
    if synth:
        g = torch.Generator().manual_seed(seed)
        sigma = float(t.float().std().item()) or 1.0
        s = (torch.randn(t.shape, generator=g) * sigma).to(t.dtype)
        if keep_zero_mask:
            s[t == 0] = 0
        t = s
    return t.to(dev)


def main():
    ap = argparse.ArgumentParser(description="Phase M5 tight-loop exact replay & ablation runner.")
    ap.add_argument("--op", default="mm", choices=["mm", "matmul", "bmm"])
    ap.add_argument("--input-a", required=True, help="Path to dumped .pt tensor for operand A")
    ap.add_argument("--input-b", required=True, help="Path to dumped .pt tensor for operand B")
    ap.add_argument("--reshape-a", default=None, help="Optional reshape for A, e.g. -1,2048")
    ap.add_argument("--reshape-b", default=None, help="Optional reshape for B, e.g. -1,1024")
    ap.add_argument("--transpose-a", action="store_true", help="Transpose last two dims of A")
    ap.add_argument("--transpose-b", action="store_true", help="Transpose last two dims of B")
    ap.add_argument("--synth-a", action="store_true", help="Ablation: replace A with matched Gaussian")
    ap.add_argument("--synth-b", action="store_true", help="Ablation: replace B with matched Gaussian")
    ap.add_argument("--keep-b-zero-mask", action="store_true",
                    help="With --synth-b, preserve exact-zero positions of real B")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)

    a = prep_tensor(args.input_a, args.reshape_a, args.transpose_a,
                    args.synth_a, False, args.seed, dev)
    b = prep_tensor(args.input_b, args.reshape_b, args.transpose_b,
                    args.synth_b, args.keep_b_zero_mask, args.seed + 1, dev)

    op_fn = {"mm": torch.mm, "matmul": torch.matmul, "bmm": torch.bmm}[args.op]
    run_once = lambda: op_fn(a, b)

    for _ in range(args.warmup):
        run_once()
    torch.npu.synchronize()

    golden, gtries = validated_golden(run_once)
    last_dim = golden.shape[-1]

    # Tight loop: accumulate per-column mismatch flags ON DEVICE (no D2H sync inside loop)
    col_any = torch.zeros((args.reps, last_dim), dtype=torch.bool, device=dev)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for i in range(args.reps):
        r = run_once()
        neq = raw_bit_neq_dev(golden, r)
        col_any[i] = neq.reshape(-1, last_dim).any(dim=0)
    torch.npu.synchronize()
    elapsed_us = (time.perf_counter() - t0) * 1e6 / max(args.reps, 1)

    ca = col_any.cpu()
    fires = int(ca.any(dim=1).sum().item())
    out = {
        "device": args.device,
        "op": args.op,
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "dtype": str(golden.dtype),
        "synth_a": args.synth_a,
        "synth_b": args.synth_b,
        "keep_b_zero_mask": args.keep_b_zero_mask,
        "golden_tries": gtries,
        "fires": fires,
        "reps": args.reps,
        "rate": round(fires / max(args.reps, 1), 6),
        "wall_us_per_rep": round(elapsed_us, 2),
    }

    if fires:
        bad_cols = collections.Counter()
        for i in range(args.reps):
            if ca[i].any():
                bad_cols.update(torch.nonzero(ca[i]).flatten().tolist())
        mod16 = collections.Counter()
        for col, cnt in bad_cols.items():
            mod16[col % 16] += cnt
        out["last_dim_mod16"] = dict(sorted(mod16.items()))
        out["bad_col_top10"] = bad_cols.most_common(10)

    print(json.dumps(out, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
