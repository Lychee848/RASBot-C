#!/usr/bin/env python3
"""Op-level pressure case DERIVED from the Qwen3-training first scene
(device2, 2026-12-14). Kernel: MatMulV2 grad_W GEMM mm(act^T[2048,4096],
grad_out[4096,1024]) bf16 ND — same binary/shapes/dispatch as the real
L3.o_proj backward (msprof-verified).

Detector recipe (validated this session, see field_reports/
qwen3_first_scene_20261214.md):
  * A: dense gaussian bf16 (real activation data NOT required)
  * B: dense gaussian + SPARSE directed zeros: single k (==2 mod16),
    j = 13+16m across ALL j-tiles. SPARSITY IS REQUIRED: dense zero grids
    (many k per column) SUPPRESS firing (16k x 15j and 16k x 64j = 0/200),
    single-k sparse rows fire (~3.5%/call).
  * tight loop with DEVICE-SIDE flag accumulation (no per-call D2H sync:
    sync-heavy loop drains the queue -> kernel 392us vs tight 267us wall /
    197us in training, and depresses firing)
  * fingerprint: bad output cols == j of fired zeros (col==13 mod16),
    bad rows clustered in an (M,N)-tile window that SHIFTS across sessions
    (training: N-tiles 33-47; later sessions: N-tiles 0-15) -> spread zeros
    across all j-tiles to cover whatever window is live.
  * golden = two consecutive bit-identical runs (flicker gate).

Usage: python repro_qwen3_gradw.py --device 2 [--reps 200]
"""
import argparse
import collections
import json

import torch
import torch_npu  # noqa: F401

M, K, N = 2048, 4096, 1024


def golden(fn, tries=12):
    prev = None
    for _ in range(tries):
        r = fn()
        if prev is not None and torch.equal(prev, r):
            return r
        prev = r
    return prev


def make_b(device, n_j_tiles=64, sigma=7.7e-6):
    b = (torch.randn(K, N) * sigma).to(torch.bfloat16).to(device)
    js = torch.tensor([13 + 16 * m for m in range(n_j_tiles)], device=device)
    b[2, js] = 0.0  # single k=2 (k==2 mod16), sparse: one zero per j-tile column
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=2)
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()
    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)

    a = (torch.randn(M, K) * 0.5).to(torch.bfloat16).to(dev)
    b = make_b(dev)
    g = golden(lambda: torch.mm(a, b))

    col_any = torch.zeros(args.reps, N, dtype=torch.bool, device=dev)
    for i in range(args.reps):
        r = torch.mm(a, b)
        col_any[i] = (g != r).any(0)
    ca = col_any.cpu()
    fires = int(ca.any(1).sum())
    out = dict(device=args.device, fires=fires, reps=args.reps)
    if fires:
        bc = collections.Counter()
        for i in range(args.reps):
            if ca[i].any():
                bc.update(torch.nonzero(ca[i]).flatten().tolist())
        out["bad_col_hist"] = dict(sorted(bc.items()))
        out["col13_frac"] = sum(v for k, v in bc.items() if k % 16 == 13) / sum(bc.values())
    print(json.dumps(out))


if __name__ == "__main__":
    main()
