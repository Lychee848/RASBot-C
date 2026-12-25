# Glossary — NPU Pressure Test Terminology

Central definitions for the terms used throughout this skill's output and docs.
**When presenting results to the user, use these terms precisely and define any
uncommon one on first use** (or point here). New terms discovered in a session
should be added here so the vocabulary stays in one place.

> Principle (see SKILL.md §0.3): every term below describes a *measurement* or
> *classification*, not a verdict of certainty — combine them, never trust one alone.

## The signal pipeline (how a fault is detected)

- **golden (基准值)** — the FIRST run's output, stored as the bit-exact reference for an
  instance. Every subsequent run is compared element-wise to the golden. A difference =
  a candidate silent error.
- **mismatch (不一致)** — a run whose output differs from the golden in ≥1 element.
- **repeat_count / rep (重复次数)** — how many times an instance re-runs vs its golden.
  Higher rep = more detection firepower for low-per-call faults (~1–5%/call).
- **golden compare** — the per-run `torch.any(golden != run)` check the harness performs.
  Its cost scales with output numel (~7µs/elem: D2H + CPU compare).

## Spatial signature (telling a real fault from an artifact — Pattern 4)

- **sparse (稀疏)** — ⚠️ refers to the **mismatched OUTPUT elements being few** (e.g. a few
  dozen out of 67M), **NOT the input being zeros**. Inputs here are dense `uniform[-1,1]`.
  Sparse+pinned = real marginal-hardware fault; whole-tensor = algorithmic artifact.
- **pinned / 钉死** — corruption repeatedly landing in the SAME output coordinate (same
  column and/or row-band) across many separate runs → a fixed hardware address, not random.
- **mod / 取模** — `a mod b` = remainder of `a ÷ b`. "col ≡ 13 mod 16" means the column
  index leaves remainder 13 when divided by 16 (cols 13, 29, 45, …).
- **tile / 输出 tile** — NPU CUBE lays output in 16-element-wide groups; the position
  within a 16-wide tile (0–15) maps to one physical core's accumulator lane.
  `col ≡ 13 mod 16` = the 13th sub-lane of a tile = a specific physical slot (hardware address).
- **magnitude / 量级 (`max_abs_diff`)** — max `|golden − run|` over the mismatched cells.
  - **O(1–2)** → a wrong partial-sum/carry (real marginal-unit fault).
  - **≈ 1-ULP** → a single-bit flip (different mechanism).
  - **NaN / Inf** → numerical blow-up (artifact, Pattern 1/2).
- **1-ULP** — one unit-in-the-last-place: the smallest representable difference for a
  value; a single mantissa-bit flip. For bf16 at ~1.0, 1-ULP ≈ 0.0078. Contrast with the
  O(1–2) magnitudes of real partial-sum corruption.

## Classification (the per-case status verdict)

- **device-specific (设备相关)** — `device2_mismatches − control_mismatches` on the
  identical instance. **The trustworthy fault signal** (faulty card fails where healthy passes).
- **control (健康卡对照)** — running the IDENTICAL instance on a known-good card (device0)
  in parallel. A device2 mismatch counts as a fault ONLY if the control passes (0 mismatch).
  Filters out all-card non-determinism/numerics.
- **ok** — no mismatch, deterministic.
- **artifact (伪影)** — mismatches that occur on EVERY card (algorithmic non-determinism /
  numerical divergence) → NOT a hardware fault. Patterns 0, 1, 2, 3, 7.
- **INVALID** — a config known non-deterministic on every card (e.g. ≥5 cube streams);
  auto-excluded from the fault signal.
- **FAULT SUSPECT** — device-specific mismatch (faulty fails, control passes) → investigate.

## Fault mechanism & dynamics

- **marginal resource (边缘资源)** — a memory/accumulator unit that intermittently
  corrupts its contents under certain conditions; the suspected Pattern 5 mechanism.
- **dormant (休眠)** — a DOCUMENTED real fault currently showing 0% on its canonical
  detector(s). The marginal resource is behaving this session — NOT healed; may resurface.
- **burst / 突发** — a fault that fires in some process windows and not others, with
  inconsistent counts across identical re-runs (e.g. `[0, 0, 59/3000]`).
- **independent process (独立进程)** — a fresh `operator_harness.py` invocation = new
  torch init / device launch layout = an independent trial. Required because a matmul
  bad column DRIFTS per process; ≥3 independent processes are needed to trust a clean run
  (Pattern 6 Lesson 5) or to characterize a burst.
- **resurface (复现/重现)** — a dormant fault firing again in a new session/env.

## Operator geometry

- **M / K / N (matmul)** — `A[M,K] × B[K,N] = C[M,N]`. **K** = contraction (reduction) axis.
  - **square** = M=N=K (e.g. `[8192,8192]²`).
  - **long-K** = K larger than M,N (e.g. `[8192,16384]×[16384,8192]`, K=16384).
  - **large-N** = N larger (e.g. `[16384,4096]×[4096,16384]`, N=16384).
- **dim** — the axis a scan/reduction runs along. `cumsum dim=1` = column-axis scan.
- **distribution** — how input values are generated: `uniform[-1,1]` (dense random),
  `normal`, `ones`, `sparse_uniform`, etc.
- **input sparsity (输入稀疏) / zero_fraction** — ⚠️ DISTINCT from "sparse" (mismatch
  sparsity) above. This means **literal zero elements in the INPUT tensor** — a fraction
  `zero_fraction` of input elements are exactly 0 (harness `distribution: "sparse_uniform"`
  with `distribution_params.zero_fraction`). Field prior (2026-07-16): **large-shape matmul
  with sparse inputs AMPLIFIES the device2 marginal-unit fault ~10× and fires every process**
  (R16: sparse matmul ~1.2-1.3%/proc, 3/3 procs; dense ~0.1-0.3%, 1/22 procs). Dense-only
  inputs are a structural blind spot. Do NOT confuse with "sparse" = few corrupted OUTPUT
  elements (the Pattern 4 discriminator).
- **bf16 / fp16 / fp32** — bfloat16 / float16 / float32 dtypes. bf16 is the most
  fault-exposing for CUBE/scan/reduction (fp32's wider accumulator can mask the fault).

## Hardware units (NPU)

- **CUBE** — matrix-multiply unit (matmul, conv, bmm, addmm).
- **VECTOR** — element-wise / reduction / scan unit (cumsum runs here as a scan).
- **SCALAR / L1 / L2 / MTE** — scalar ops / on-chip caches / memory-transfer-engine.

## Model-to-Op Extraction (Phase M)

- **first scene (第一现场)** — the earliest training/inference step and tensor where the faulty
  card diverges from golden with **clean upstream inputs** (ruling out downstream propagation)
  and passes healthy-card noise-floor & structural-fingerprint checks.
- **first operator (第一算子)** — the API call producing the first-scene divergence; decomposed
  in M2a into its underlying math **primitive** (e.g. `grad_W` GEMM inside `F.linear.backward`).
- **primitive attribution (原语归属)** — mapping a high-level API/module divergence to a single
  underlying kernel primitive (0 extra runs when dump I/O granularity already separates sub-ops).
- **noise floor (噪声地板)** — the baseline divergence measured by running the identical workload
  twice on a healthy card or healthy replica group (e.g. `cross_entropy` fp32 scalar ~1e-6, or
  cross-run distributed comm/optimizer ULP drift ~1e-6). Must be calibrated before claiming SDC.
- **tolerance compare (容差比对)** — comparing relative `Norm`/`Max` drift across cross-run or
  cross-group distributed replicas (where bitwise MD5 is invalid due to comm ULP nondeterminism),
  setting the threshold 3–4 orders above the calibrated noise floor (e.g. `1e-2`).
- **exact replay (精确回放)** — re-executing the attributed primitive standalone on the exact
  dumped `.pt` input tensors captured at the first scene. Mandatory first test in M5 before any
  synthetic stimulus design.
- **factor ablation (逐项消融)** — replacing one input/execution factor at a time starting from a
  firing exact replay (values → synthetic, mask → subset, full tile coverage, shape shrink) while
  requiring firing to survive at each step.
- **hot-window shift (热点窗口漂移)** — the defective hardware resource's active `(M, N)`-tile
  window moving across sessions or processes (e.g. N-tiles 33–47 during training vs 0–15 in later
  sessions). Synthetic triggers must span all tile windows to avoid missing the live window.
- **tight-loop device-side check (紧循环设备侧校验)** — accumulating mismatch flags on-device inside
  the rep loop and syncing to CPU only once after the loop. Avoids per-call D2H syncs that drain
  the NPU queue, inflate kernel wall-time, and suppress SDC firing.
- **kernel dispatch vs tiling** — static binary selection (`MatMulV2` vs `MatMulV3`, determined
  purely by shape/dtype/format/transpose/SoC/CANN and mappable via `randn` sweep) vs dynamic
  per-launch tiling (K-blocking & tile→AICore mapping).
- **escalation ladder (升级阶梯)** — staged fallback when Level-0 isolated op stays NULL after
  passing the 5-point construction audit: Level 0 (pure op) → Level 1 (op + background stress /
  timing context) → Level 2 (`nn.Module` / minimal subgraph) → Level 3 (minimal fixed-seed
  workload weights-MD5 detector).
- **rank-to-device self-proof (rank-物理卡自证)** — empirically verifying which `RANK`/`LOCAL_RANK`
  maps to which physical NPU card/SN under `torchrun` + `ASCEND_RT_VISIBLE_DEVICES`.
