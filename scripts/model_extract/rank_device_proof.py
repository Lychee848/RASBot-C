#!/usr/bin/env python3
"""Phase M0 (multi-card): Empirically prove RANK / LOCAL_RANK <-> physical NPU mapping.

`ASCEND_RT_VISIBLE_DEVICES` re-indexes logical device IDs, so launch flags alone
cannot prove which physical board corresponds to which rank. Run this script
under `torchrun` to print each rank's visible-device mapping, optional board SN,
and optional canonical detector firing count (tight loop, no per-call D2H sync).

Usage:
  torchrun --nproc_per_node=4 --master_port=29501 rank_device_proof.py \
      --probe bf16_sparse_mm --reps 200
  torchrun --nproc_per_node=4 --master_port=29501 rank_device_proof.py \
      --probe identity_only
"""
import argparse
import os
import subprocess

import torch
import torch_npu  # noqa: F401


def query_board_sn(phys_idx):
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "board", "-i", str(phys_idx)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        for line in out.splitlines():
            if "Serial Number" in line:
                return line.split(":", 1)[-1].strip()
    except Exception:
        pass
    return "unknown"


def raw_bit_neq(a, b):
    return a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)


def run_bf16_sparse_mm(dev, reps):
    g_cpu = torch.Generator().manual_seed(0)
    a = (torch.randn(8192, 8192, generator=g_cpu) * 8.0).to(torch.bfloat16).to(dev)
    b = (torch.randn(8192, 8192, generator=g_cpu) * 8.0).to(torch.bfloat16).to(dev)
    # Sparse 1% Bernoulli zeros (device-agnostic; covers all tile lanes)
    mask = torch.rand(8192, 8192, generator=g_cpu) < 0.01
    b[mask.to(dev)] = 0.0

    prev = None
    for _ in range(6):
        r = torch.mm(a, b)
        if prev is not None and not bool(raw_bit_neq(prev, r).any().item()):
            break
        prev = r
    golden = prev

    hit_flags = torch.zeros(reps, dtype=torch.bool, device=dev)
    for i in range(reps):
        hit_flags[i] = raw_bit_neq(golden, torch.mm(a, b)).any()
    torch.npu.synchronize()
    return int(hit_flags.cpu().sum().item())


def main():
    ap = argparse.ArgumentParser(description="Verify multi-card rank <-> physical device mapping.")
    ap.add_argument("--probe", default="bf16_sparse_mm",
                    choices=["identity_only", "bf16_sparse_mm"])
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    vis_list = [x.strip() for x in vis.split(",") if x.strip()]
    phys_id = vis_list[local_rank] if local_rank < len(vis_list) else str(local_rank)
    sn = query_board_sn(phys_id)

    dev = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(dev)

    if args.probe == "identity_only":
        print(
            f"RANK={rank} LOCAL_RANK={local_rank} PHYS_ID={phys_id} SN={sn} "
            f"VIS={vis or '(unset)'}",
            flush=True,
        )
        return

    fires = run_bf16_sparse_mm(dev, args.reps)
    tag = "<== FAULT FIRED" if fires > 0 else "(clean)"
    print(
        f"RANK={rank} LOCAL_RANK={local_rank} PHYS_ID={phys_id} SN={sn} "
        f"VIS={vis or '(unset)'} -> {args.probe} {fires}/{args.reps} {tag}",
        flush=True,
    )


if __name__ == "__main__":
    main()
