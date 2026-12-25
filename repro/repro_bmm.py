#!/usr/bin/env python3
"""Minimal reproducer for the device2 bmm fault (Pattern 5, CUBE K-reduction surface).

Runs torch.bmm on a FIXED pair of inputs bf16, golden-compares every re-run against
the first run ON DEVICE (no D2H sync -> tight loop, sustained pressure -> high trigger
rate). A real fault = device2 mismatches where a healthy card does not.

Signature to confirm Pattern 5: corrupted columns are ALL  ≡ 13 mod 16  (100%),
magnitude O(1-2)+ partial-sum corruption, sparse+pinned.

Usage:
    python repro_bmm.py                 # default: device 2 (faulty), 200 reps
    python repro_bmm.py --device 0      # healthy control -> expect 0%
    python repro_bmm.py --device 2 --reps 500
"""
import argparse, torch, torch_npu

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=2, help="NPU device id (2=faulty, 0=control)")
    ap.add_argument("--reps", type=int, default=200, help="number of re-runs vs golden")
    args = ap.parse_args()

    d, N = args.device, args.reps
    torch.npu.set_device(d)
    A = torch.rand(4, 8192, 16384, dtype=torch.bfloat16, device=f"npu:{d}")
    B = torch.rand(4, 16384, 8192, dtype=torch.bfloat16, device=f"npu:{d}")

    g = torch.bmm(A, B)                       # golden = first run
    mm, ex = 0, []
    for i in range(N):
        r = torch.bmm(A, B)
        if torch.any(g != r):
            mm += 1
            if len(ex) < 3:
                pos = (g != r).nonzero()[:5]
                cols = pos[:, -1].tolist()    # last axis = output column
                ex.append(([c % 16 for c in cols], round((g - r).abs().max().item(), 2)))
        if (i + 1) % 50 == 0:
            print(f"  ...{i+1}/{N} runs, {mm} mismatches so far")

    print(f"\ndevice{d}: bmm [4,8192,16384]x[4,16384,8192] bf16 -> {mm}/{N} = {100*mm/N:.1f}%")
    print("  col(last-ax) mod16 :", [e[0] for e in ex], " (Pattern 5 = 13)")
    print("  max_abs_diff       :", [e[1] for e in ex], " (O(1-2)+ partial-sum)")
    if mm == 0:
        print("  -> 0 mismatches (healthy card, or faulty card in a dormant window).")

if __name__ == "__main__":
    main()
