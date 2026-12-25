#!/usr/bin/env python3
"""Phase M2/M3: Device-agnostic raw-bit tensor forensic analyzer.

Compares dumped .pt tensors across steps (supports BOTH single-card
`golden/stepN/proc*/dump_tensor_data/*.pt` and multi-rank
`root/stepN/rankK/dump_tensor_data/*.pt` layouts), locates the FIRST
bit-mismatched tensor, and extracts device-agnostic error structure:
  1. Spatial geometry: element count, sparsity, last-dim / second-last-dim
     mod-16 histograms, joint (row%16, col%16) fractal slot top-k, contiguous
     16-element M-tile / N-tile block spans.
  2. Magnitude & bit-level structure: max_abs_diff, max_rel_err, sample
     golden/target values, and raw-bit XOR bit-position histogram (separates
     single-bit / carry-chain flips from diffuse mantissa/reduction noise).
  3. Optional input-operand census (`--inspect-inputs`): inspects matching
     `*.input.*` tensors for exact zeros (`== 0.0`), zero fraction, denormals,
     magnitude stats, and (k%16, j%16) zero correlation with bad output cols.

Uses raw-bit comparison on CPU (`uint8` view) so `-0.0` vs `+0.0` and distinct
NaN payloads are detected accurately (guards against FP-19 `torch.equal` traps),
and gracefully skips rare truncated `.pt` files.

Usage:
  # Single-card
  python analyze_first_scene.py --golden tns_golden --target tns_target \
      --steps 12 --inspect-inputs
  # Multi-rank DDP
  python analyze_first_scene.py --root ddp_tns --gold-rank 0 --tgt-rank 2 \
      --steps 12 --inspect-inputs
"""
import argparse
import collections
import glob
import json
import os

import torch


def raw_bit_neq(g: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Element-wise raw-bit inequality mask on CPU (handles -0.0 & NaN payloads)."""
    g_c = g.detach().cpu().contiguous()
    t_c = t.detach().cpu().contiguous()
    esize = g_c.element_size()
    if esize == 1:
        return g_c.view(torch.uint8) != t_c.view(torch.uint8)
    if esize == 2:
        return g_c.view(torch.int16) != t_c.view(torch.int16)
    if esize == 4:
        return g_c.view(torch.int32) != t_c.view(torch.int32)
    if esize == 8:
        return g_c.view(torch.int64) != t_c.view(torch.int64)
    g_b = g_c.view(torch.uint8).reshape(*g_c.shape, esize)
    t_b = t_c.view(torch.uint8).reshape(*t_c.shape, esize)
    return (g_b != t_b).any(dim=-1)


def xor_bit_histogram(g_bad: torch.Tensor, t_bad: torch.Tensor) -> dict:
    """Count how often each raw bit position flipped across mismatched elements."""
    g_c = g_bad.detach().cpu().contiguous()
    t_c = t_bad.detach().cpu().contiguous()
    nbits = g_c.element_size() * 8
    int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}.get(
        g_c.element_size()
    )
    if int_dtype is None:
        return {}
    if nbits < 64:
        mask = (1 << nbits) - 1
        gv = g_c.view(int_dtype).to(torch.int64) & mask
        tv = t_c.view(int_dtype).to(torch.int64) & mask
    else:
        gv = g_c.view(torch.int64)
        tv = t_c.view(torch.int64)
    xv = gv ^ tv
    hist = {}
    for b in range(nbits):
        cnt = int(((xv >> b) & 1).sum().item())
        if cnt:
            hist[b] = cnt
    return hist


def safe_load(path):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        return obj if isinstance(obj, torch.Tensor) else None
    except Exception:
        return None


def find_step_dir(base, step, rank=None):
    if rank is not None:
        p = os.path.join(base, f"step{step}", f"rank{rank}", "dump_tensor_data")
        return p if os.path.isdir(p) else None
    matches = sorted(glob.glob(os.path.join(base, f"step{step}", "proc*", "dump_tensor_data")))
    if matches:
        return matches[0]
    direct = os.path.join(base, f"step{step}", "dump_tensor_data")
    return direct if os.path.isdir(direct) else None


def inspect_operand(name, tensor, bad_cols=None):
    t = tensor.detach().cpu()
    info = {
        "name": name,
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "numel": int(t.numel()),
    }
    if t.is_floating_point() or t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        tf = t.float()
        zero_mask = (t == 0)
        nz = int(zero_mask.sum().item())
        info["exact_zeros"] = nz
        info["zero_frac"] = round(nz / max(t.numel(), 1), 6)
        finite = torch.isfinite(tf)
        info["nonfinite"] = int((~finite).sum().item())
        if finite.any():
            af = tf[finite].abs()
            info["abs_mean"] = float(af.mean().item())
            info["abs_max"] = float(af.max().item())
            nonzero_af = af[af > 0]
            if nonzero_af.numel():
                info["abs_min_nonzero"] = float(nonzero_af.min().item())
        if nz > 0 and t.ndim >= 2:
            zpos = zero_mask.nonzero()
            info["zero_last_dim_mod16_top4"] = collections.Counter(
                (zpos[:, -1] % 16).tolist()
            ).most_common(4)
            info["zero_prev_dim_mod16_top4"] = collections.Counter(
                (zpos[:, -2] % 16).tolist()
            ).most_common(4)
            if bad_cols:
                bad_col_set = set(bad_cols)
                last_cols = zpos[:, -1].tolist()
                hits = sum(1 for c in last_cols if c in bad_col_set)
                info["zeros_on_bad_cols"] = hits
    return info


def main():
    ap = argparse.ArgumentParser(description="Raw-bit first-scene tensor forensic analysis.")
    ap.add_argument("--golden", default=None, help="Golden dump root (single-card mode)")
    ap.add_argument("--target", default=None, help="Target dump root (single-card mode)")
    ap.add_argument("--root", default=None, help="Shared dump root (multi-rank DDP mode)")
    ap.add_argument("--gold-rank", type=int, default=0)
    ap.add_argument("--tgt-rank", type=int, default=2)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--exclude", nargs="*", default=["cross_entropy"],
                    help="Noise-floor tensor name substrings to exclude")
    ap.add_argument("--inspect-inputs", action="store_true",
                    help="Also inspect sibling input tensors of the first diverging API")
    ap.add_argument("--json-out", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    if args.root:
        gold_base, tgt_base = args.root, args.root
        gold_rank, tgt_rank = args.gold_rank, args.tgt_rank
    elif args.golden and args.target:
        gold_base, tgt_base = args.golden, args.target
        gold_rank, tgt_rank = None, None
    else:
        ap.error("Provide either (--golden and --target) or --root")

    timeline = []
    first = None
    skipped = 0

    for step in range(args.steps):
        gdir = find_step_dir(gold_base, step, gold_rank)
        tdir = find_step_dir(tgt_base, step, tgt_rank)
        if not gdir or not tdir:
            continue
        names = sorted(
            os.path.basename(p)[:-3] for p in glob.glob(os.path.join(gdir, "*.pt"))
        )
        step_diffs = []
        for name in names:
            if any(ex in name for ex in args.exclude):
                continue
            gp = os.path.join(gdir, f"{name}.pt")
            tp = os.path.join(tdir, f"{name}.pt")
            if not os.path.exists(tp):
                continue
            g = safe_load(gp)
            t = safe_load(tp)
            if g is None or t is None:
                skipped += 1
                continue
            if g.shape != t.shape or g.dtype != t.dtype:
                step_diffs.append((name, g, t, None, -1, gdir))
                continue
            neq = raw_bit_neq(g, t)
            n_bad = int(neq.sum().item())
            if n_bad > 0:
                step_diffs.append((name, g, t, neq, n_bad, gdir))
        if step_diffs:
            timeline.append((step, [(n, c) for n, _, _, _, c, _ in step_diffs]))
            if first is None:
                first = (step, step_diffs)

    print("=== diff timeline (raw-bit) ===")
    for step, items in timeline:
        preview = ", ".join(f"{n}({c})" for n, c in items[:6])
        print(f"step {step}: {len(items)} mismatched tensors -> {preview}")
    if skipped:
        print(f"(skipped {skipped} unreadable/truncated .pt pairs)")

    if first is None:
        print("NO mismatch found in this run. Firing is stochastic: rerun, check noise floor, "
              "or verify fault activity with a bookend detector.")
        return

    step, diffs = first
    name, g, t, neq, n_bad, gdir = diffs[0]
    summary = {
        "first_scene_step": step,
        "tensor_name": name,
        "shape": list(g.shape),
        "dtype": str(g.dtype),
        "n_bad": n_bad,
        "numel": int(g.numel()),
        "sparsity": round(n_bad / max(g.numel(), 1), 8) if n_bad >= 0 else None,
        "other_mismatched_at_step": [(x[0], x[4]) for x in diffs[1:]],
    }

    print(f"\n=== FIRST SCENE: step {step}, tensor {name}, {n_bad}/{g.numel()} bad elements ===")
    print("shape:", list(g.shape), "dtype:", g.dtype)

    bad_cols = None
    if neq is not None:
        pos = neq.nonzero()
        if pos.ndim == 2 and pos.shape[1] >= 1:
            last_dim = pos[:, -1]
            col_mod16 = dict(sorted(collections.Counter((last_dim % 16).tolist()).items()))
            bad_cols = sorted(last_dim.unique().tolist())
            summary["last_dim_mod16"] = col_mod16
            summary["unique_last_dim_sample"] = bad_cols[:20]
            summary["n_tile_blocks_16"] = sorted(set(c // 16 for c in bad_cols))[:20]
            print("last-dim mod16:", col_mod16)
            print("unique last-dim (first 20):", bad_cols[:20])
            print("N-tiles (col//16, first 20):", summary["n_tile_blocks_16"])
        if pos.ndim == 2 and pos.shape[1] >= 2:
            prev_dim = pos[:, -2]
            row_mod16 = dict(sorted(collections.Counter((prev_dim % 16).tolist()).items()))
            bad_rows = sorted(prev_dim.unique().tolist())
            joint_mod16 = collections.Counter(
                zip((prev_dim % 16).tolist(), (pos[:, -1] % 16).tolist())
            ).most_common(8)
            summary["prev_dim_mod16"] = row_mod16
            summary["m_tile_blocks_16"] = sorted(set(r // 16 for r in bad_rows))[:20]
            summary["joint_mod16_top8"] = [
                {"row_mod16": r, "col_mod16": c, "count": cnt}
                for (r, c), cnt in joint_mod16
            ]
            print("prev-dim mod16:", row_mod16)
            print("M-tiles (row//16, first 20):", summary["m_tile_blocks_16"])
            print("joint (row%16, col%16) top8:", joint_mod16)

        g_bad, t_bad = g[neq], t[neq]
        if g.is_floating_point() or g.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            diff = (g_bad.float() - t_bad.float()).abs()
            rel = diff / g_bad.float().abs().clamp(min=1e-30)
            summary["max_abs_err"] = float(diff.max().item())
            summary["max_rel_err"] = float(rel.max().item())
            summary["sample_golden"] = [float(x) for x in g_bad[:6].float().tolist()]
            summary["sample_target"] = [float(x) for x in t_bad[:6].float().tolist()]
            print(f"max_abs_err: {summary['max_abs_err']:.6g}, max_rel_err: {summary['max_rel_err']:.6g}")
            print("sample golden:", summary["sample_golden"])
            print("sample target:", summary["sample_target"])

        xhist = xor_bit_histogram(g_bad, t_bad)
        summary["xor_bit_histogram"] = xhist
        print("raw-bit XOR histogram (bit_idx: count):", xhist)

    if args.inspect_inputs:
        # Match sibling *.input.* tensors sharing the same API prefix
        api_prefix = name.split(".output.")[0].split(".input.")[0]
        base_api = api_prefix.replace(".backward", "").replace(".forward", "")
        in_files = sorted(
            glob.glob(os.path.join(gdir, f"{base_api}.*.input.*.pt"))
            + glob.glob(os.path.join(gdir, f"{api_prefix}.input.*.pt"))
        )
        seen = set()
        operands = []
        print("\n=== operand census (golden inputs of suspect API) ===")
        for fp in in_files:
            oname = os.path.basename(fp)[:-3]
            if oname in seen:
                continue
            seen.add(oname)
            tens = safe_load(fp)
            if tens is None:
                continue
            info = inspect_operand(oname, tens, bad_cols=bad_cols)
            operands.append(info)
            print(" ", json.dumps(info))
        summary["operand_census"] = operands

    if diffs[1:]:
        print("\nalso mismatched at first step:")
        for other in diffs[1:8]:
            print(f"  {other[0]} ({other[4]} elems)")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("\nwrote", args.json_out)


if __name__ == "__main__":
    main()
