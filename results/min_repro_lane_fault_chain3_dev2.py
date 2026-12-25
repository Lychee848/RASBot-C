#!/usr/bin/env python3
"""
dev12 数值故障 — 三连 matmul 检测版 (chain3)
====================================================================
在 min_repro_lane_fault.py 的检测点 (原 115 行: 空闲沿后的单次检测 matmul)
之后**连续追加 2 个 matmul**, 即空闲沿后背靠背执行 3 个相同的 matmul,
分别与 golden 比对, 统计:
  - 每个位置 (pos1/pos2/pos3) 各自的 SDC 触发概率
  - 触发组合 (bitmask): 故障是单次瞬态 (仅 pos1) 还是窗口内持续
    (pos1+2+3 全中) — 用于判断故障的时间尺度/持续性
  - 每个位置的 pinned-lane 指纹 (col%16) 与最大相对误差

背景与必要条件 (继承自 min_repro_lane_fault.py):
  故障: bf16/fp16 matmul 静默计算错误, pinned-lane 指纹 (错误列恒 ≡ 2 mod 16),
        相对误差 0.1% ~ 400%, 设备特异 (健康对照卡 dev0 累计数万 reps 全 0)。
  三个必要条件 (缺一不激发, 均为实测):
    1. 空闲沿: 率随 t_off 单调上升 (200ms→20%, 500ms→30%, ≥2s→80-91%)
    2. 数据模式: 有效配方集随 epoch 变化, 默认 6 配方混合轮转免疫
    3. 激发态: 硅片内部自发翻转, 外部不可制造。**0 激发 ≠ 卡健康**

用法:
  python3 min_repro_lane_fault_chain3.py                 # 混合轮转, 每配方 10 reps
  python3 min_repro_lane_fault_chain3.py --reps 30       # 更高置信度
  python3 min_repro_lane_fault_chain3.py --mode single --dist randn --scale 1.0
  python3 min_repro_lane_fault_chain3.py --device 0      # 健康对照卡
退出码: 0=未激发, 1=激发 (故障复现), 2=用法/环境错误
"""
import argparse
import sys
import time

import torch
import torch_npu  # noqa: F401

# M = K = N = 2048
M = N = 2048
K = 8192
BURST = 10
CHAIN = 3  # 空闲沿后连续检测的 matmul 个数
# (tag, kind, scale) — 与 min_repro_lane_fault.py 相同的混合轮转配方
MIX = [("randn_x1", "randn", 1.0), ("randn_x025", "randn", 0.25),
       ("randn_x1_b", "randn", 1.0), ("unif_025", "uniform", 0.25),
       ("unif_1", "uniform", 1.0), ("randn_x00625", "randn", 0.0625)]


def gen(kind, scale, dt, dev):
    if kind == "randn":
        a = torch.randn(M, K, dtype=dt, device=dev) * scale
        b = torch.randn(K, N, dtype=dt, device=dev) * scale
    else:
        a = (torch.rand(M, K, dtype=dt, device=dev) * 2 - 1) * scale
        b = (torch.rand(K, N, dtype=dt, device=dev) * 2 - 1) * scale
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=2)
    ap.add_argument("--reps", type=int, default=10,
                    help="每个配方的 rep 数 (mix 模式) 或总 rep 数 (single)")
    ap.add_argument("--t-off-ms", type=float, default=2000.0)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    ap.add_argument("--warmup-s", type=float, default=30.0)
    ap.add_argument("--mode", choices=["mix", "single"], default="mix")
    ap.add_argument("--dist", choices=["randn", "uniform"], default="randn")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    if args.dtype == "fp16":
        dt = torch.float16
    elif args.dtype == "bf16":
        dt = torch.bfloat16
    elif args.dtype == "fp32":
        dt = torch.float32
    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")

    recipes = MIX if args.mode == "mix" else [
        (f"{args.dist}_x{args.scale}", args.dist, args.scale)]

    mats = {}
    for tag, kind, scale in recipes:
        mats[tag] = list(gen(kind, scale, dt, dev)) + [None]

    t0 = time.time()
    while time.time() - t0 < args.warmup_s:
        for tag in mats:
            torch.matmul(mats[tag][0], mats[tag][1])
    torch.npu.synchronize()
    for tag in mats:
        a, b = mats[tag][0], mats[tag][1]
        g = torch.matmul(a, b).clone()          # golden 双采样校验
        torch.npu.synchronize()
        g1 = torch.matmul(a, b).clone()
        torch.npu.synchronize()
        if not bool((g == g1).all().item()):
            print(f"WARNING: [{tag}] golden 不稳定 (激发态可能极活跃),"
                  " 继续但以首次为准")
        mats[tag][2] = g

    # 每配方 × 每位置独立统计; combo 记录触发位掩码 (bit0=pos1 ... bit2=pos3)
    stats = {tag: {"pos": [{"firing": 0, "mods": set(), "max_rel": 0.0}
                           for _ in range(CHAIN)],
                   "combo": {}} for tag in mats}
    t_start = time.time()
    for i in range(args.reps):
        for tag in mats:
            a, b, golden = mats[tag]
            for _ in range(BURST):
                torch.matmul(a, b)
            torch.npu.synchronize()
            time.sleep(args.t_off_ms / 1000.0)   # 空闲沿: 必要条件
            # ---- 检测点: 背靠背 CHAIN 个 matmul, 中间无 sleep / 无 sync ----
            rs = [torch.matmul(a, b) for _ in range(CHAIN)]
            torch.npu.synchronize()

            mask = 0
            for p, r in enumerate(rs):
                ne = r != golden
                n = int(ne.sum().item())
                if not n:
                    continue
                mask |= 1 << p
                st = stats[tag]["pos"][p]
                st["firing"] += 1
                cols = ne.nonzero(as_tuple=False)[:8, 1].tolist()
                m_ = sorted({c % 16 for c in cols})
                st["mods"] |= set(m_)
                rel = ((r[ne].float() - golden[ne].float()).abs()
                       / golden[ne].float().abs().clamp_min(1e-6)).max().item()
                st["max_rel"] = max(st["max_rel"], rel)
                print(f"FIRING rep {i} [{tag}] pos{p + 1}/{CHAIN}"
                      f" t_off={args.t_off_ms}ms:"
                      f" n_err={n} col%16={m_} max_rel={rel:.6f}",
                      flush=True)
            if mask:
                stats[tag]["combo"][mask] = stats[tag]["combo"].get(mask, 0) + 1

    wall = time.time() - t_start
    n_reps_total = args.reps * len(recipes)
    combo_total = {}
    for st in stats.values():
        for m, c in st["combo"].items():
            combo_total[m] = combo_total.get(m, 0) + c

    print(f"\n=== device={args.device} dtype={args.dtype} mode={args.mode}"
          f" t_off={args.t_off_ms}ms reps={args.reps}×{len(recipes)}配方"
          f" chain={CHAIN} wall={wall:.0f}s ===")
    any_firing = False
    for tag, st in stats.items():
        pos_desc = "  ".join(
            f"pos{p + 1}: {sp['firing']}/{args.reps}"
            f" ({100.0 * sp['firing'] / args.reps:.1f}%)"
            f" col_mod16={sorted(sp['mods'])} max_rel={sp['max_rel']:.4f}"
            for p, sp in enumerate(st["pos"]))
        print(f"  [{tag}]\n      {pos_desc}")
        if st["combo"]:
            any_firing = True
            combos = ", ".join(
                f"{'+'.join(f'pos{p + 1}' for p in range(CHAIN) if m >> p & 1)}"
                f"×{c}"
                for m, c in sorted(st["combo"].items()))
            print(f"      组合: {combos}")

    pos_totals = [sum(st["pos"][p]["firing"] for st in stats.values())
                  for p in range(CHAIN)]
    all_mods = [set().union(*(st["pos"][p]["mods"] for st in stats.values()))
                for p in range(CHAIN)]
    pos_max_rel = [max((st["pos"][p]["max_rel"] for st in stats.values()),
                       default=0.0) for p in range(CHAIN)]

    print("\n--- 按位置合计 (所有配方) ---")
    for p in range(CHAIN):
        print(f"  pos{p + 1}: firing={pos_totals[p]}/{n_reps_total}"
              f" ({100.0 * pos_totals[p] / n_reps_total:.1f}%)"
              f"  col_mod16={sorted(all_mods[p])}"
              f"  max_rel={pos_max_rel[p]:.4f}")
    if combo_total:
        print("--- 触发组合合计 ---")
        for m, c in sorted(combo_total.items()):
            names = "+".join(f"pos{p + 1}" for p in range(CHAIN) if m >> p & 1)
            print(f"  {names}: {c} 次")
        n_all3 = combo_total.get(0b111, 0)
        n_only1 = combo_total.get(0b001, 0)
        print(f"解读: 仅pos1={n_only1} 次 (单次瞬态),"
              f" pos1+2+3 全中={n_all3} 次 (窗口内持续故障)")

    if any_firing:
        mods_union = set().union(*all_mods) if all_mods else set()
        verdict = ("故障复现" if mods_union == {13}
                   else "激发 (但指纹异常, 需人工核查)")
        print(f"判定: {verdict} — pinned-lane col≡13 mod16 指纹(device2)"
              f"{'匹配' if mods_union == {13} else '不匹配'}")
        sys.exit(1)
    print("判定: 未激发。注意: 0 激发不等于健康 — 激发态会自发翻转,"
          " 请稍后复测或加大 --reps 长跑")
    sys.exit(0)


if __name__ == "__main__":
    main()
