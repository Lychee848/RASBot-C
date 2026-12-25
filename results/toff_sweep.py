#!/usr/bin/env python3
"""
t_off sweep for chain3-style idle-edge excitation on device2 (Pattern 5 lane-13).
Design inherited from min_repro_lane_fault_chain3.py:
  burst 10 matmuls -> idle edge (t_off) -> 3 back-to-back detection matmuls.
Sweep: t_off = 500..2000 ms step 100; each point = 300 edges
  (unif_1 x150 + unif_025 x150; randn recipes excluded — 0/160 on device2).
Per-point output row appended to CSV after each t_off (crash-safe partials).
"""
import argparse, csv, os, sys, time
import torch
import torch_npu  # noqa: F401

M = N = 2048
K = 8192
BURST = 10
CHAIN = 3
RECIPES = [("unif_1", 1.0), ("unif_025", 0.25)]  # (tag, scale), uniform [-s, s)
REPS_PER_RECIPE = 150
T_OFFS = list(range(500, 2001, 100))


def gen(scale, dev):
    a = (torch.rand(M, K, dtype=torch.bfloat16, device=dev) * 2 - 1) * scale
    b = (torch.rand(K, N, dtype=torch.bfloat16, device=dev) * 2 - 1) * scale
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup-s", type=float, default=30.0)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")

    mats = {}
    for tag, scale in RECIPES:
        mats[tag] = list(gen(scale, dev)) + [None]

    t0 = time.time()
    while time.time() - t0 < args.warmup_s:
        for tag in mats:
            torch.matmul(mats[tag][0], mats[tag][1])
    torch.npu.synchronize()
    for tag in mats:
        a, b = mats[tag][0], mats[tag][1]
        g = torch.matmul(a, b).clone()
        torch.npu.synchronize()
        g1 = torch.matmul(a, b).clone()
        torch.npu.synchronize()
        if not bool((g == g1).all().item()):
            print(f"WARNING: [{tag}] golden unstable", flush=True)
        mats[tag][2] = g

    new = not os.path.exists(args.out)
    fh = open(args.out, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(["device", "t_off_ms", "edges", "edges_firing",
                    "edge_rate_pct", "pos1", "pos2", "pos3",
                    "pos_checks", "pos_rate_pct", "all_col13",
                    "max_rel", "max_n_err", "wall_s"])

    for t_off in T_OFFS:
        stats = {tag: {"pos": [0] * CHAIN, "combo": set()} for tag in mats}
        max_rel = 0.0
        max_n = 0
        col13_only = True
        edges_firing = 0
        t_start = time.time()
        for i in range(REPS_PER_RECIPE):
            for tag in mats:
                a, b, golden = mats[tag]
                for _ in range(BURST):
                    torch.matmul(a, b)
                torch.npu.synchronize()
                time.sleep(t_off / 1000.0)
                rs = [torch.matmul(a, b) for _ in range(CHAIN)]
                torch.npu.synchronize()
                mask = 0
                for p, r in enumerate(rs):
                    ne = r != golden
                    n = int(ne.sum().item())
                    if not n:
                        continue
                    mask |= 1 << p
                    stats[tag]["pos"][p] += 1
                    max_n = max(max_n, n)
                    cols = ne.nonzero(as_tuple=False)[:8, 1].tolist()
                    mods = {c % 16 for c in cols}
                    if mods != {13}:
                        col13_only = False
                    rel = ((r[ne].float() - golden[ne].float()).abs()
                           / golden[ne].float().abs().clamp_min(1e-6)).max().item()
                    max_rel = max(max_rel, rel)
                if mask:
                    edges_firing += 1
                    stats[tag]["combo"].add(mask)
        wall = time.time() - t_start
        n_edges = REPS_PER_RECIPE * len(RECIPES)
        pos = [sum(stats[t]["pos"][p] for t in stats) for p in range(CHAIN)]
        row = [args.device, t_off, n_edges, edges_firing,
               f"{100.0 * edges_firing / n_edges:.2f}",
               pos[0], pos[1], pos[2], n_edges * CHAIN,
               f"{100.0 * sum(pos) / (n_edges * CHAIN):.2f}",
               col13_only, f"{max_rel:.4f}", max_n, f"{wall:.0f}"]
        w.writerow(row)
        fh.flush()
        print("ROW", row, flush=True)
    fh.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
