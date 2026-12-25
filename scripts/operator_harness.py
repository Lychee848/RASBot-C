#!/usr/bin/env python3
"""
NPU Operator Execution Harness

Executes pressure test instances on NPU hardware, records golden values,
and compares subsequent runs to detect silent computation errors.
"""

import argparse
import json
import os
import sys
import time
import uuid
from typing import Any, Optional


def generate_input(config: dict, device: Any) -> Any:
    """Generate an input tensor according to config."""
    import torch

    # NPU harness: tensor creation needs an EXPLICIT npu device. A bare int
    # device index is interpreted as CUDA, which on a CPU-only torch build
    # ("...+cpu", torch.version.cuda is None) raises "Torch not compiled with
    # CUDA enabled". Normalize an int id to "npu:<id>". (The Stream constructor
    # in execute_ops still receives the raw int, which it requires.) This is
    # always correct for an NPU harness regardless of the torch build.
    if isinstance(device, int):
        device = f"npu:{device}"

    shape = config["shape"]
    dtype_str = config.get("dtype", "bfloat16")
    distribution = config.get("distribution", "normal")
    dist_params = config.get("distribution_params", {})

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }
    dtype = dtype_map.get(dtype_str, torch.bfloat16)

    if distribution == "normal":
        mean = dist_params.get("mean", 0.0)
        std = dist_params.get("std", 1.0)
        t = torch.normal(mean, std, shape, device=device)
    elif distribution == "uniform":
        low = dist_params.get("low", -1.0)
        high = dist_params.get("high", 1.0)
        t = torch.empty(shape, device=device).uniform_(low, high)
    elif distribution in ("sparse_uniform", "sparse"):
        # Field prior (2026-07-16): matmul with LARGE + SPARSE (elements == 0) inputs
        # triggers the device2 marginal-unit fault more readily than dense inputs (dense
        # uniform[-1,1] rarely fired across R11-R15). Generate dense uniform, then zero out
        # a `zero_fraction` of elements via a FIXED mask. Inputs are generated ONCE per
        # instance and reused across all runs, so the zero pattern is deterministic ->
        # golden bit-exact comparison stays valid. (NOTE: this is INPUT sparsity — literal
        # zeros in the input — distinct from "mismatch sparsity" = few corrupted outputs.)
        low = dist_params.get("low", -1.0)
        high = dist_params.get("high", 1.0)
        zero_fraction = dist_params.get("zero_fraction", 0.5)
        t = torch.empty(shape, device=device).uniform_(low, high)
        zero_mask = torch.rand(shape, device=device) < zero_fraction
        t = t.masked_fill(zero_mask, 0.0)
    elif distribution == "sparse_normal":
        # Gaussian base + zero mask (2026-11-03 sparse-mechanism experiment): lets
        # "dense normal" vs "normal+zeros" differ ONLY by the zero mask, isolating
        # sparsity from the base distribution. Same fixed-input determinism as above.
        mean = dist_params.get("mean", 0.0)
        std = dist_params.get("std", 1.0)
        zero_fraction = dist_params.get("zero_fraction", 0.5)
        t = torch.normal(mean, std, shape, device=device)
        zero_mask = torch.rand(shape, device=device) < zero_fraction
        t = t.masked_fill(zero_mask, 0.0)
    elif distribution == "normal_fixed_zeros":
        # Gaussian base + EXACTLY `zero_count` zeros at controlled positions
        # (2026-11-03 round_002: dose vs position decomposition of the sparse
        # trigger). Base values drawn on CPU with a seeded generator -> arms
        # sharing `seed` get IDENTICAL base tensors; zero positions are a seeded
        # prefix of one permutation of the eligible set -> count variants are
        # NESTED (c1 c c16 c ...), so dose-response reads as "only zeros added".
        # Eligibility filters: last-dim residue (col_mod/col_res, col_neq inverts)
        # and first-dim residue (row_mod/row_res). For operand B [K,N]: col =
        # output column (lane mapping col%16), row = accumulation index k.
        mean = dist_params.get("mean", 0.0)
        std = dist_params.get("std", 1.0)
        count = int(dist_params.get("zero_count", 0))
        col_mod = dist_params.get("col_mod")
        col_res = int(dist_params.get("col_res", 0))
        col_neq = bool(dist_params.get("col_neq", False))
        row_mod = dist_params.get("row_mod")
        row_res = int(dist_params.get("row_res", 0))
        seed = int(dist_params.get("seed", 0))
        # round_005 (2026-11-11 bit-level ablation, H-a exponent-gap vs H-b
        # zero-special-path): optional fill_value replaces 0.0 at the selected
        # positions (e.g. -0.0, min-denormal 2^-133, 2^-64/2^-32/2^-16 ladder).
        # Omitted => 0.0 => behavior and instance ids unchanged vs old configs.
        fill_value = dist_params.get("fill_value")
        g = torch.Generator().manual_seed(seed)
        t = torch.normal(mean, std, shape, generator=g)
        if count > 0:
            rows, cols = shape[0], shape[-1]
            rmask = torch.ones(rows, dtype=torch.bool) if row_mod is None \
                else (torch.arange(rows) % int(row_mod)) == row_res
            # Optional absolute-row window [row_lo, row_hi) — round_003 E4 uses this
            # to restrict the accumulation index k to a quarter of the K extent
            # (absolute-position dependence test, complementing the mod-residue scans).
            row_lo = dist_params.get("row_lo")
            row_hi = dist_params.get("row_hi")
            if row_lo is not None or row_hi is not None:
                ar = torch.arange(rows)
                win = torch.ones(rows, dtype=torch.bool)
                if row_lo is not None:
                    win &= ar >= int(row_lo)
                if row_hi is not None:
                    win &= ar < int(row_hi)
                rmask &= win
            cmask = torch.ones(cols, dtype=torch.bool) if col_mod is None \
                else (torch.arange(cols) % int(col_mod)) == col_res
            if col_neq:
                cmask = ~cmask
            elig = (rmask[:, None] & cmask[None, :]).reshape(-1).nonzero().flatten()
            if count > elig.numel():
                raise ValueError(f"zero_count {count} > eligible {elig.numel()}")
            pick = elig[torch.randperm(elig.numel(), generator=g)[:count]]
            mask = torch.zeros(rows * cols, dtype=torch.bool)
            mask[pick] = True
            t = t.reshape(-1).masked_fill(
                mask, 0.0 if fill_value is None else float(fill_value)).reshape(shape)
        t = t.to(device)
    elif distribution == "ones":
        t = torch.ones(shape, device=device)
    elif distribution == "mixed":
        # sign x 10^U(-k,k): maximal exponent diversity + sign cancellation.
        # Strongest known bare-run stimulus for the device2 marginal bf16 ADD
        # lane (session_20260831 R4: 10.27%/call on cumsum [16384,8192]).
        # CPU-seeded so arms sharing `seed` get identical inputs (same
        # determinism contract as normal_fixed_zeros).
        k = float(dist_params.get("exp_range", 9.0))
        seed = int(dist_params.get("seed", 0))
        g = torch.Generator().manual_seed(seed)
        u = torch.rand(shape, generator=g) * (2.0 * k) - k
        s = torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0)
        t = (s * torch.pow(10.0, u)).to(device)
    elif distribution == "zeros":
        t = torch.zeros(shape, device=device)
    elif distribution == "high_entropy":
        t = torch.randint(0, 256, shape, device=device, dtype=torch.uint8)
    elif distribution == "bit_pattern":
        pattern = dist_params.get("pattern", 0xAAAAAAAA)
        t = torch.full(shape, pattern, device=device, dtype=torch.int32)
    else:
        t = torch.randn(shape, device=device)

    return t.to(dtype)


def resolve_operator(op_path: str):
    """Resolve an operator path string to a callable.

    Note: torch_npu installs its kernels by monkey-patching the `torch` and
    `torch.nn.functional` namespaces. The catalog/hw-mapping use `torch_npu.<op>`
    style paths, but those attributes usually do NOT exist directly on the
    `torch_npu` module — the call must go through `torch.<op>` (which dispatches
    to the NPU backend when given NPU tensors). So we try, in order:
    torch_npu -> torch.nn.functional -> torch, and fall back across namespaces.
    """
    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401  (ensures the patch is applied)

    op_name = None
    if op_path.startswith("torch_npu."):
        op_name = op_path[len("torch_npu."):]
    elif op_path.startswith("torch.nn.functional."):
        op_name = op_path[len("torch.nn.functional."):]
        if hasattr(F, op_name):
            return getattr(F, op_name)
    elif op_path.startswith("torch.ops.npu."):
        op_name = op_path[len("torch.ops.npu."):]
        return getattr(torch.ops.npu, op_name)
    elif op_path.startswith("torch."):
        op_name = op_path[len("torch."):]

    if op_name is None:
        raise ValueError(f"Unknown operator path: {op_path}")

    # Resolve in priority order; most NPU ops live on torch.*
    for ns in (torch, torch_npu, F):
        obj = getattr(ns, op_name, None)
        if callable(obj):
            return obj
    raise ValueError(f"Operator '{op_name}' not found in torch / torch_npu / F (from '{op_path}')")


def run_single_instance(
    instance: dict,
    device: Any,
    torch_stream: Any,
    results: list,
    instance_index: int,
) -> list:
    """Run a single-instance pressure test. Returns list of result dicts."""
    import torch
    results_list = []

    op_paths = instance["operators"]
    mode = instance.get("execution_mode", "single")
    stream_count = instance.get("stream_count", 1)
    input_configs = instance.get("input_configs", [])
    operator_config = instance.get("operator_config", {})
    repeat_count = instance.get("repeat_count", 100)

    instance_id = instance.get("instance_id", str(uuid.uuid4()))

    # Generate fixed inputs (same for all runs of this instance)
    inputs = [generate_input(cfg, device) for cfg in input_configs]

    # Resolve operators
    ops = [resolve_operator(op) for op in op_paths]

    # --- First run: record golden ---
    golden_results = execute_ops(ops, inputs, mode, stream_count, operator_config, device, torch_stream)
    golden_tries = 1
    if operator_config.get("verify_golden"):
        # 2026-10-19 lesson: at high firing rates the first run can itself be
        # corrupted (~55%/call observed), poisoning every later comparison.
        # Adopt a golden only after TWO CONSECUTIVE bit-identical runs
        # (golden_tries itself is a fault-rate side-signal: dev2 4-12, dev0 2).
        while golden_tries < 12:
            chk = execute_ops(ops, inputs, mode, stream_count, operator_config, device, torch_stream)
            golden_tries += 1
            if not compare_results(golden_results, chk, mode):
                break
            golden_results = chk
    results_list.append({
        "instance_id": instance_id,
        "run_index": 0,
        "is_golden": True,
        "mismatch": False,
        "mismatch_details": None,
        "golden_tries": golden_tries,
        "timestamp": time.time(),
    })

    # --- Subsequent runs: compare ---
    for run_idx in range(1, repeat_count + 1):
        try:
            run_results = execute_ops(ops, inputs, mode, stream_count, operator_config, device, torch_stream)
            mismatches = compare_results(golden_results, run_results, mode)

            results_list.append({
                "instance_id": instance_id,
                "run_index": run_idx,
                "is_golden": False,
                "mismatch": len(mismatches) > 0,
                "mismatch_details": mismatches if mismatches else None,
                "timestamp": time.time(),
            })
        except Exception as e:
            results_list.append({
                "instance_id": instance_id,
                "run_index": run_idx,
                "is_golden": False,
                "mismatch": None,
                "error": str(e),
                "timestamp": time.time(),
            })

    return results_list


def execute_ops(ops, inputs, mode, stream_count, operator_config, device, torch_stream):
    """Execute operators according to mode. Returns list of result tensors (on CPU)."""
    import torch

    # Tensor-creation device: a bare int device index is interpreted as CUDA and
    # fails on a CPU-only torch build (see generate_input note). Normalize to an
    # explicit npu device for tensor creation (empty_like etc.), while keeping the
    # raw int `device` for the Stream constructors below (which require an int).
    tdev = f"npu:{device}" if isinstance(device, int) else device

    # Optional per-call keyword args for operators that need them
    # (e.g. clamp(min=,max=), transpose(dim0, dim1), topk(k)). For multi-op chains,
    # op_kwargs can be a list aligned with ops.
    raw_kwargs = operator_config.get("op_kwargs", {})
    op_kwargs_list = None
    if isinstance(raw_kwargs, list):
        op_kwargs_list = raw_kwargs
    elif raw_kwargs:
        op_kwargs_list = [raw_kwargs] * len(ops)
    kwargs0 = (op_kwargs_list[0] if op_kwargs_list else {}) or {}

    def _to_cpu_list(result):
        """Flatten an operator result into a list of CPU tensors/scalars."""
        if isinstance(result, (list, tuple)):
            out = []
            for r in result:
                out.append(r.cpu() if isinstance(r, torch.Tensor) else r)
            return out
        return [result.cpu() if isinstance(result, torch.Tensor) else result]

    if mode == "single":
        with torch.cuda.stream(torch_stream):
            result = ops[0](*inputs, **kwargs0)
        torch.cuda.synchronize()
        return _to_cpu_list(result)

    elif mode == "fwd_bwd":
        # Make inputs require grad for backward
        inputs_with_grad = []
        for inp in inputs:
            if inp.dtype in (torch.float32, torch.float16, torch.bfloat16):
                inp_grad = inp.detach().clone().requires_grad_(True)
                inputs_with_grad.append(inp_grad)
            else:
                inputs_with_grad.append(inp)

        with torch.cuda.stream(torch_stream):
            fwd_result = ops[0](*inputs_with_grad, **kwargs0)
            if isinstance(fwd_result, torch.Tensor) and fwd_result.requires_grad:
                fwd_result.sum().backward()
        torch.cuda.synchronize()

        results = _to_cpu_list(fwd_result)
        # Also capture gradients if available
        for inp in inputs_with_grad:
            if hasattr(inp, 'grad') and inp.grad is not None:
                results.append(inp.grad.cpu())
        return results

    elif mode == "chain":
        results = []
        current = inputs[0]
        streams = [torch.cuda.Stream(device=device) for _ in range(stream_count)]
        for i, op in enumerate(ops):
            kw = (op_kwargs_list[i] if op_kwargs_list and i < len(op_kwargs_list) else {}) or {}
            with torch.cuda.stream(torch_stream):
                if isinstance(current, (list, tuple)):
                    current = op(*current, **kw)
                else:
                    current = op(current, **kw)
            torch.cuda.synchronize()
            results.extend(_to_cpu_list(current))
        return results

    elif mode == "multi_stream":
        streams = [torch.cuda.Stream(device=device) for _ in range(stream_count)]
        results = [None] * stream_count
        stream_roles = operator_config.get("stream_roles", {})
        sdma_cfg = operator_config.get("sdma_config", {})
        # How many compute iterations to run on each compute stream per run.
        # Keeping compute busy for a sustained window is what lets SDMA load
        # transients couple into the compute circuits (Principle 5).
        compute_iters = int(sdma_cfg.get("compute_iters", 20))

        # Two-pass submission so compute and SDMA run CONCURRENTLY (Principle
        # 4/5). Pass 1 submits every NON-SDMA stream first: op dispatch is
        # async, so these calls return once work is QUEUED on the device and the
        # device starts computing immediately. Pass 2 then submits the SDMA
        # stream's intermittent copy cycle, whose host-blocking time.sleep()
        # would otherwise SERIALIZE the streams — submitted first, that sleep
        # blocks the host before compute is even queued, so compute and SDMA
        # never overlap and the load-transient coupling never happens (this was
        # a latent bug: multi_stream looked stressed but wasn't). With compute
        # already queued, the device runs compute + SDMA copies concurrently
        # while the host sleeps, and the SDMA burst/idle duty cycle creates the
        # current surges that couple into the live compute — the real trigger.
        def _role(i):
            return stream_roles.get(str(i), "compute")

        compute_indices = [i for i in range(stream_count)
                           if not (_role(i).startswith("sdma") or _role(i).startswith("bg_"))]
        sdma_indices = [i for i in range(stream_count)
                        if _role(i).startswith("sdma") or _role(i).startswith("bg_")]

        # Pass 1 — compute streams (async, queues on device, returns fast).
        for s_idx in compute_indices:
            role = _role(s_idx)
            with torch.cuda.stream(streams[s_idx]):
                if role == "cube_compute":
                    # CUBE: matmul in a tight loop to sustain unit pressure.
                    # Re-derive from FIXED inputs each iteration (NOT a power
                    # iteration) — matmul(cur, cur.t()) diverges to NaN within a
                    # few bf16 iterations, producing a 100% bogus mismatch on
                    # every device including healthy ones.
                    a = inputs[min(s_idx, len(inputs) - 1)]
                    b = inputs[min(s_idx + 1, len(inputs) - 1)]
                    if a.dim() == 2 and b.dim() == 2:
                        cur = torch.matmul(a, b.t())
                        for _ in range(max(0, compute_iters - 1)):
                            cur = torch.matmul(a, b.t())
                    else:
                        cur = torch.matmul(a, a.t())
                        for _ in range(max(0, compute_iters - 1)):
                            cur = torch.matmul(a, a.t())
                    results[s_idx] = cur
                elif role in ("vector_compute", "compute", "compute_continuous"):
                    # VECTOR / default compute: run the operator in a loop.
                    # "compute_continuous" keeps a stream busy while an
                    # intermittent SDMA stream on another stream cycles on/off.
                    # Re-apply to the fixed input each iteration (stability).
                    # Pass op_kwargs (e.g. cumsum dim=1) so kwarg-bound ops can
                    # run UNDER multi-stream / load-transient stress — needed to
                    # wake a dormant marginal-resource fault (SKILL.md §3.3.1).
                    a = inputs[min(s_idx, len(inputs) - 1)]
                    cur = ops[0](a, **kwargs0)
                    for _ in range(max(0, compute_iters - 1)):
                        cur = ops[0](a, **kwargs0)
                    results[s_idx] = cur
                else:
                    # Fallback: single operator call
                    a = inputs[min(s_idx, len(inputs) - 1)]
                    results[s_idx] = ops[0](a, **kwargs0)

        # Pass 2 — load stream(s): SDMA copies and bandwidth/power background
        # roles. Now the device is already executing the queued compute, so the
        # load (and any host time.sleep gaps) overlaps the live compute instead
        # of preceding it.
        for s_idx in sdma_indices:
            role = _role(s_idx)
            with torch.cuda.stream(streams[s_idx]):
                if role == "sdma_burn":
                    # MindCluster-AscendNPUBurn sdma_burst port: overlapping
                    # in-buffer D2D aclrtMemcpyAsync loop (dst=base, src=base+
                    # buffer/8, copy=7/8*buffer) via the session-built
                    # sdma_burn_lib extension. Continuous (NPUBurn burst mode
                    # with sleep_sec=0). loop_num sizes the burst so the copy
                    # queue covers the compute window (~1.15x margin).
                    import sys as _sys
                    _lib_dir = sdma_cfg.get("burn_lib_dir")
                    if _lib_dir and _lib_dir not in _sys.path:
                        _sys.path.insert(0, _lib_dir)
                    import sdma_burn_lib as _burn
                    buffer_mb = int(sdma_cfg.get("buffer_mb", 64))
                    loop_num = int(sdma_cfg.get("loop_num", 1000))
                    buf = torch.zeros(buffer_mb * 1024 * 1024, dtype=torch.uint8, device=tdev)
                    _burn.sdma_burst_v2(buf, loop_num)
                    results[s_idx] = None  # load-only: overlapping-copy content is UB, never compare
                elif role == "bg_d2d_copy":
                    # Plain PyTorch D2D copy background (round_006, 2026-11-11
                    # equivalence test): does generic torch copy_ traffic on a
                    # side stream drive the same device copy engine as the
                    # NPUBurn sdma_burn port and amplify the cumsum detector
                    # equally? Buffer decoupled from detector input; d2d_iters
                    # sized to cover the compute_iters window (~1.2x margin).
                    d2d_mb = int(sdma_cfg.get("d2d_mb", 64))
                    d2d_iters = int(sdma_cfg.get("d2d_iters", 300))
                    _s = torch.empty(d2d_mb * 1024 * 1024, dtype=torch.uint8, device=tdev)
                    _d = torch.empty_like(_s)
                    for _ in range(d2d_iters):
                        _d.copy_(_s, non_blocking=True)
                    results[s_idx] = None  # load-only background, never compared
                elif role == "bg_vector_bw":
                    # Compute-side HBM traffic generator (E2/E3): out-of-place
                    # mul on a big fp32 tensor, read+write `vector_mb` per iter.
                    vector_mb = int(sdma_cfg.get("vector_mb", 256))
                    vec_iters = int(sdma_cfg.get("vec_iters", 100))
                    x = torch.ones(vector_mb * 1024 * 1024 // 4, dtype=torch.float32, device=tdev)
                    y = torch.empty_like(x)
                    for _ in range(vec_iters):
                        torch.mul(x, 1.0000001, out=y)
                    results[s_idx] = None  # load-only background, never compared
                elif role == "bg_cube_bw":
                    # Dense-matmul background (E2/E3): fixed inputs re-multiplied
                    # (NOT power iteration — that NaNs out, see cube_compute).
                    cm = int(sdma_cfg.get("cube_m", 4096))
                    ck = int(sdma_cfg.get("cube_k", 4096))
                    cn = int(sdma_cfg.get("cube_n", 4096))
                    cube_iters = int(sdma_cfg.get("cube_iters", 50))
                    cube_sleep_ms = float(sdma_cfg.get("cube_sleep_ms", 0))
                    _ga = torch.randn(cm, ck, dtype=torch.bfloat16, device=tdev)
                    _gb = torch.randn(ck, cn, dtype=torch.bfloat16, device=tdev)
                    cur = torch.matmul(_ga, _gb)
                    for _ in range(max(0, cube_iters - 1)):
                        cur = torch.matmul(_ga, _gb)
                        if cube_sleep_ms > 0:
                            # duty-cycled cube: host sleep idles this stream so
                            # average POWER is tunable down to the SDMA arm's
                            # level (E3 power-matching); queued compute on the
                            # detector stream keeps running during the sleep.
                            time.sleep(cube_sleep_ms / 1000.0)
                    results[s_idx] = None  # load-only: concurrent matmul is whole-tensor
                    # non-deterministic even on healthy cards (smoke: 16.7M/16.7M diffs)
                else:
                    # SDMA data movement: copy a large tensor repeatedly.
                    src = inputs[0]
                    dst = torch.empty_like(src, device=tdev)
                    n_copies = int(sdma_cfg.get("copy_iters", 30))
                    intermittent = bool(sdma_cfg.get("intermittent", False)) or role == "sdma_copy_intermittent"
                    if intermittent:
                        # Active burst -> idle gap -> active burst. The low->high
                        # load transition at each restart is the current surge that
                        # couples into concurrent compute streams (Principle 5).
                        active_s = float(sdma_cfg.get("active_duration_s", 0.5))
                        idle_s = float(sdma_cfg.get("idle_duration_s", 0.8))
                        n_bursts = int(sdma_cfg.get("n_bursts", 3))
                        for burst in range(n_bursts):
                            t0 = time.time()
                            while time.time() - t0 < active_s:
                                dst.copy_(src)
                            if burst < n_bursts - 1:
                                time.sleep(idle_s)
                    else:
                        for _ in range(n_copies):
                            dst.copy_(src)
                    results[s_idx] = dst

        for s in streams:
            s.synchronize()

        return [r.cpu() if isinstance(r, torch.Tensor) else r for r in results]

    else:
        raise ValueError(f"Unknown execution mode: {mode}")


def compare_results(golden: list, current: list, mode: str) -> list:
    """Compare golden vs current results. Returns list of mismatch details."""
    import torch
    mismatches = []

    for stream_idx, (g, c) in enumerate(zip(golden, current)):
        if isinstance(g, torch.Tensor) and isinstance(c, torch.Tensor):
            if g.shape != c.shape:
                mismatches.append({
                    "stream_index": stream_idx,
                    "type": "shape_mismatch",
                    "golden_shape": list(g.shape),
                    "current_shape": list(c.shape),
                })
            else:
                diff = torch.any(g != c)
                if diff.item():
                    mismatch_mask = (g != c)
                    mismatch_count = mismatch_mask.sum().item()
                    mismatch_positions = []
                    if mismatch_count > 0:
                        indices = torch.nonzero(mismatch_mask)
                        for pos in indices[:10].tolist():
                            mismatch_positions.append(pos)
                    # Magnitude diagnostics: how big is the corruption? A 1-ULP
                    # bit-flip gives a tiny diff vs the value; a NaN/garbage write
                    # gives a huge diff. Compute only over the mismatched cells
                    # (cheap) and only for floating dtypes (cast-safe).
                    mag = {}
                    try:
                        if g.is_floating_point() and mismatch_count > 0:
                            gd = g.to(torch.float32)
                            cd = c.to(torch.float32)
                            dd = (gd - cd).abs()
                            mm_vals = dd[mismatch_mask.to(torch.float32).bool()]
                            mag = {
                                "max_abs_diff": float(mm_vals.max().item()),
                                "mean_abs_diff": float(mm_vals.mean().item()),
                            }
                            # also report relative magnitude vs the golden values
                            # at those cells (guard /0)
                            gv = gd[mismatch_mask.to(torch.float32).bool()].abs()
                            nonz = gv > 0
                            if nonz.any():
                                rel = (mm_vals[nonz] / gv[nonz])
                                mag["max_rel_diff"] = float(rel.max().item())
                    except Exception:
                        pass
                    entry = {
                        "stream_index": stream_idx,
                        "type": "value_mismatch",
                        "mismatch_count": mismatch_count,
                        "total_elements": int(g.numel()),
                        "mismatch_positions": mismatch_positions,
                    }
                    entry.update(mag)
                    mismatches.append(entry)
        elif type(g) != type(c) or g != c:
            mismatches.append({
                "stream_index": stream_idx,
                "type": "type_or_value_mismatch",
                "golden_type": str(type(g)),
                "current_type": str(type(c)),
            })

    return mismatches


def main():
    parser = argparse.ArgumentParser(description="NPU Operator Pressure Test Harness")
    parser.add_argument("--instances", "-i", required=True,
                        help="Path to instances.json")
    parser.add_argument("--output", "-o", required=True,
                        help="Path to results.jsonl output")
    parser.add_argument("--machine-id", "-m", default="unknown",
                        help="Machine identifier")
    parser.add_argument("--device-id", "-d", type=int, default=0,
                        help="NPU device ID")
    parser.add_argument("--monitor", action="store_true",
                        help="Poll npu-smi (AIC/AIV util, power, temp) per instance; attach load_metrics to the golden record")
    parser.add_argument("--monitor-device", type=int, default=None,
                        help="npu-smi device index for monitoring (defaults to --device-id)")
    args = parser.parse_args()

    if args.monitor:
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        from npu_smi_monitor import NpuSmiMonitor
        print(f"[monitor] enabled — polling npu-smi device "
              f"{args.monitor_device if args.monitor_device is not None else args.device_id}", flush=True)

    import torch

    if not hasattr(torch, 'npu') and not hasattr(torch, 'cuda'):
        print("Error: NPU device not available. Ensure torch_npu is installed.", file=sys.stderr)
        sys.exit(1)

    # Use NPU device
    # IMPORTANT: honor --device-id by actually setting the device. Without this the
    # harness would run on device 0 regardless of --device-id, missing the faulty card.
    # torch_npu implements the stream/device API on `torch.npu`, but this harness was
    # written against `torch.cuda.*`. Route torch.cuda -> torch.npu so all the existing
    # torch.cuda.{stream,Stream,synchronize} calls work, and keep `device` as an int index
    # (the Stream constructor rejects a torch.device("npu:N") object).
    try:
        import torch_npu
        torch_npu.npu.set_device(args.device_id)
        torch.cuda = torch.npu  # compatibility shim: route torch.cuda.* -> torch.npu.*
        device = args.device_id
        torch_stream = torch.npu.current_stream()
    except Exception:
        device = args.device_id
        torch_stream = torch.cuda.current_stream()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with open(args.instances) as f:
        instances = json.load(f)

    if isinstance(instances, dict):
        instances = instances.get("instances", [instances])

    total_instances = len(instances)
    all_results = []

    # Stream results incrementally so partial data survives a timeout/SIGTERM.
    # Without this, a kill mid-run discards EVERYTHING (the old code only wrote at the end).
    # IMPORTANT: append mode ("a"), NOT "w". Opening with "w" truncates the file, so a
    # second harness invocation against the same --output path silently DESTROYS the
    # prior run's results. Use a fresh output path per run, or this appends correctly.
    out_f = open(args.output, "a", buffering=1)

    def flush_new(rows):
        for r in rows:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out_f.flush()

    print(f"Running {total_instances} instances on device {args.device_id}...")

    for idx, instance in enumerate(instances):
        print(f"  [{idx + 1}/{total_instances}] {instance.get('operators', ['unknown'])[0]} "
              f"mode={instance.get('execution_mode', 'single')} "
              f"repeats={instance.get('repeat_count', 100)}", flush=True)
        mon = None
        if args.monitor:
            mon = NpuSmiMonitor(args.monitor_device if args.monitor_device is not None else args.device_id)
            mon.start()
        try:
            results = run_single_instance(instance, device, torch_stream, all_results, idx)
            if mon is not None:
                mon.stop()
                if results:
                    results[0]["load_metrics"] = mon.summary()
            all_results.extend(results)
            flush_new(results)
        except Exception as e:
            if mon is not None:
                mon.stop()
            print(f"    Error running instance: {e}", file=sys.stderr)
            err_row = {
                "instance_id": instance.get("instance_id", "unknown"),
                "run_index": -1,
                "is_golden": False,
                "mismatch": None,
                "error": str(e),
                "timestamp": time.time(),
            }
            all_results.append(err_row)
            flush_new([err_row])

    out_f.close()

    # Write results
    with open(args.output, "a") as f:
        pass  # results already streamed above; kept for compatibility

    mismatch_count = sum(1 for r in all_results if r.get("mismatch", False))
    total_runs = sum(1 for r in all_results if not r.get("is_golden", True) and r.get("mismatch") is not None)
    error_count = sum(1 for r in all_results if r.get("error"))

    print(f"\nDone. {total_runs} runs, {mismatch_count} mismatches ({mismatch_count / max(total_runs, 1) * 100:.4f}%), "
          f"{error_count} errors. Results written to {args.output}")


if __name__ == "__main__":
    main()
