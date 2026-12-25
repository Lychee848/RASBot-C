# Test-Case Design Lookup Guide — Component→Fault→Detector

How to **design a detector operator for a suspected faulty component**, and how to
**read back which component failed** from the mismatch signature. Complements
`operator_hw_mapping.md` (operator→hardware, forward) with the reverse + diagnostic layer.

> Factory metaphor (used throughout): the chip is a workshop. HBM = warehouse,
> MTE = forklifts, L2 = staging shelf, L1/L0 = each worker's desk, CUBE = matrix-multiply
> machine, VECTOR = element-math bench, SCALAR = single-number calculator, bus = corridors.

---

## 1. How to use this guide

1. **Designing a round** → pick the component you suspect (§3), run its detector operators.
2. **Reading a result** → take the mismatch POSITIONS + MAGNITUDE (always record both,
   not just counts) → look up the fingerprint in §4 → identify the suspected component.
3. **Confirming a hypothesis** → pair every "should-fire" detector with **specificity
   controls** (same shape/dtype, one axis/factor changed) that should stay 0% (§5).

---

## 2. The NPU compute pipeline (layered map)

Data flows top→bottom. Each layer can fail independently; each failure leaves a
**different fingerprint**.

```
        ┌────────────────────────────────────────────────────────┐
  ⑧ Bus │  corridors: connects cores / dies / cards              │  cross-die transfer
        ├────────────────────────────────────────────────────────┤
  ① HBM  │  warehouse: all tensors live here (62GB)               │  storage cell fault
        ├────────────────────────────────────────────────────────┤
  ⑦ MTE  │  forklifts: move data HBM↔unit (copy/transpose/reshape)│  in-transit corruption
        ├────────────────────────────────────────────────────────┤
  ② L2   │  staging shelf: shared on-chip cache (192MB)           │  cache-line fault
        ├────────────────────────────────────────────────────────┤
  ③ L1/L0│  worker's desk: per-core local buffer + accumulators   │  per-core local fault
        ├────────────────────────────────────────────────────────┤
  ④ CUBE │  matrix-multiply machine (matmul / conv / bmm)         │  ★ accumulator-lane fault
  ⑤ VECT │  element-math bench (add/relu/scan/cumsum/reduction)   │  ★ accumulator-lane fault
  ⑥ SCAL │  single-number calculator (index / scalar ops)        │  index-logic fault
        └────────────────────────────────────────────────────────┘
```

---

## 3. Per-component fault catalog (component → fault → signature → detector)

| # | Component (中文) | How it fails | Fingerprint (signature) | Detector operators |
|---|------------------|--------------|-------------------------|--------------------|
| ① | **HBM / device memory** (显存) | stuck-at cell, bit-flip, row-hammer | **fixed element index** fails every run; magnitude is a **power of 2** (1-ULP ≈ 0.0078 for bf16@1.0); position **op-independent** | bit-pattern tensors (walking-1s, checkerboard) written then read-back-compared; large-tensor SDMA copy loops; `clone`+compare |
| ② | **L2 cache** (二级缓存) | a cache line corrupts | fails only when data **resides in that line**; triggers near working-set ≈ L2 size (192MB) | matmul/ops whose working-set straddles the L2 boundary; evict-then-reload tile patterns |
| ③ | **L1 / L0 buffer** (一级缓存/寄存器) | per-core local storage marginal | corruption **bound to one core / one tile**; reproducible at same tile coords | small-tile matmul loop (reuses L1); fixed-tile-address probes |
| ④ | **CUBE accumulator** (矩阵累加器) | marginal accumulator **lane** | **col ≡ 13 mod 16**; magnitude **O(1–2)** partial-sum; bad column **drifts per process**; sparse+pinned | **bf16 matmul large-K** (long contraction); `conv2d`; `bmm`; sparse-input variant amplifies (~7×) |
| ⑤ | **VECTOR accumulator** (向量/scan 累加器) | marginal scan accumulator lane | col ≡ 13 mod 16; O(1–2); **row band** (~0.5×M, fixed within process); rate scales with ROWS | **bf16 `cumsum` dim=1** large rows; `logcumsumexp` dim=1 (candidate) |
| ⑥ | **SCALAR unit** (标量单元) | scalar / index-logic fault | mismatch **bound to specific index values** (certain lookups always wrong) | `gather` / `scatter` / `index_add` / `index_select`; scalar-tensor ops |
| ⑦ | **MTE / DMA** (搬运引擎) | corruption during data movement | **only moved tensors** mismatch (transpose/reshape/copy output), the compute itself was correct | `copy` / `transpose` / `reshape` / `contiguous` on large tensors; ⚠️ **single-stream only** — concurrent SDMA triggers Pattern 7 non-determinism on EVERY card |
| ⑧ | **Bus / interconnect** (互连) | cross-die/cross-core transfer fault | corrupted data **all crossed the bus**; multi-card/die ops | large cross-die transfers; `all_reduce` / collective comms |

---

## 4. Diagnostic key — observed signature → suspected component

Read the mismatch **positions + magnitude**, then look up:

| Observed fingerprint | Suspected component |
|----------------------|---------------------|
| fixed element index + magnitude = power of 2 (1-ULP) | ① HBM / ② L2 / ③ cache **storage** fault |
| fixed tile-lane (col≡13 mod 16) + O(1–2) + sparse + stochastic in time | ④ CUBE or ⑤ VECTOR **accumulator-lane** fault (disambiguate by operator: matmul/conv→CUBE, cumsum/scan→VECTOR) |
| whole-tensor / NaN / per-card-probabilistic / differs every run | **NOT hardware** — numerical artifact (Patterns 0/1/2/3/7); exclude via healthy control |
| only moved (transpose/reshape/copy) tensors mismatch, raw compute clean | ⑦ MTE / ⑧ bus |
| mismatch bound to specific index values | ⑥ SCALAR |

**Always confirm with a healthy card**: a real fault = faulty card fails where the healthy
control passes (the analyzer's `--control` device-specific delta).

---

## 5. Detector design principles

A detector reliably excites a suspected fault only when it matches the fault's requirements.
For the **accumulator-lane** class (④/⑤, the device2 Pattern 5 family) all four must hold:

1. **Match the datapath** — use the dtype/axis that routes through the faulty unit.
   (bf16 only for device2; fp32 uses a wider accumulator that avoids the marginal lane;
   dim=1 only — dim=0 compiles to a different kernel/pipeline.)
2. **Hit the address** — the shape must span the tile-lane / address that maps to the
   marginal physical slot (cols ≥ 14 so lane 13 exists; enough rows/K to reach the tile block).
3. **Be an accumulation op** — must write per-output-element partial sums into the tile
   (scan like cumsum, or K-reduction like matmul). Reductions-to-scalar (sum/prod) and
   non-accumulating elementwise ops do NOT exercise the lane.
4. **Maximize accumulation steps (scale)** — more rows / larger-K = more times the marginal
   lane is exercised per call = higher per-call probability. Size is a **probability
   multiplier (lottery tickets)**, NOT a pressure/heat threshold.

**General rules (all fault classes):**
- Pair every detector with **specificity controls**: identical shape/dtype, change exactly
  one factor (dtype fp32↔bf16, dim 0↔1, cumsum↔sum, dense↔sparse). Controls that stay 0%
  while the detector fires prove the mechanism is narrow, not generic pressure.
- **Record POSITIONS + MAGNITUDE**, not just mismatch counts — the fingerprint (§4) is
  the only way to identify the component.
- **Run ≥1 healthy card in parallel**; count a mismatch as a fault ONLY if the control
  passes (filters all-card non-determinism / numerics).
- **≥3 independent processes** to trust a firing OR a clean run on an intermittent card
  (Pattern 6 Lesson 5).
- **Avoid concurrent-SDMA multi_stream** for bit-exact detection (Pattern 7).

---

## 6. Worked example — device2 Pattern 5 (accumulator-lane, ④+⑤)

Suspected: marginal bf16 accumulator lane at col≡13 mod 16.

| Detector (fires) | Why it matches (§5 req) | Specificity control (0%) | What it proves |
|------------------|-------------------------|--------------------------|----------------|
| `cumsum [16384,8192] bf16 dim=1 uniform` ~5% | bf16 + lane13 + scan-accumulate + large rows | `cumsum fp32 dim=1` = 0% | bf16-datapath-specific |
| | | `cumsum bf16 dim=0` = 0% | scan-axis/kernel-specific |
| | | `sum bf16 dim=1` = 0% | accumulation-required (not generic reduce) |
| `matmul [8192,16384]×[16384,8192] bf16` ~1.6–13% | bf16 + lane13 + K-reduction + large-K | matmul fp32 = 0% | same lane, CUBE path |
| sparse-input matmul zf≈0.05 ~100% | amplifier (matmul-specific) | sparse on cumsum ≈ no transfer | amplifier is CUBE-specific |

Fingerprint read-back (§4): col≡13 mod16 = 100%, O(1–2) magnitude, sparse+pinned,
row-band — unambiguously ④/⑤ accumulator-lane (NOT HBM, which would show fixed-index +
1-ULP). Confirmed by device0 control = 0% throughout.
