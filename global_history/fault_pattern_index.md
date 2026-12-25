# Fault Pattern Index

Machine-generated **inverted index** over the patterns documented in
[`references/global_fault_patterns.md`](../references/global_fault_patterns.md).

Purpose: a fast reverse-lookup — "given a hardware unit / operator family /
dtype / mode, which known patterns apply?" — so the next round's design can
quickly check whether a candidate test case is already covered by a known
artifact or real-fault signature, without re-reading the full narrative file.

This file is a **supplement**, not a substitute:
- `references/global_fault_patterns.md` is the human-authored narrative
  (full description, mechanism, reproduction recipe, recommendations) — the
  source of truth. Do NOT duplicate that prose here.
- This file only holds **pointers**: structured keys → Pattern IDs (and a
  one-line tag). Every entry must map to an existing Pattern in the narrative.

Relationship to the other `global_history/` files:
- `operator_error_rates.json` — per-**operator** cross-machine detection rates.
- `execution_archive.jsonl` — append-only per-round/per-convergence log.
- this file — per-**pattern** inverted index (the missing third dimension).

---

## By Hardware Unit

| HW unit | Pattern IDs | Notes |
|---------|-------------|-------|
| CUBE | 0, 1, 5 | 0/1 = artifacts; 5 = real bf16 scan/cube output-tile corruption |
| VECTOR | 2, 5 | 2 = sqrt/log signed artifact; 5 surfaces via cumsum (scan) |
| (algorithmic) | 0, 1, 3, 7 | non-determinism / numerical, not a HW unit fault |
| diagnostic | 4, 6 | 4 = spatial discriminator; 6 = hunt methodology (not configs) |

## By Operator Family

| Operator family | Pattern IDs |
|-----------------|-------------|
| matmul / mm / bmm / addmm / linear / einsum / **gmm (npu_grouped_matmul)** | 0, 1, 5 (gmm/mm/addmm/linear/einsum CONFIRMED firing 2026-07-27, col13=1.000) |
| baddbmm (fused aclnnBaddbmm) | clean for 5 (0/359 at bmm-optimal recipe ⇒ fused kernel ≠ bmm datapath; kernel-specificity like conv2d) |
| cumsum | 5 |
| sum / prod (large reduction) | (clean for Pattern 5 — proves cumsum is scan-path-specific, NOT a generic accumulator) |
| cummax / cummin (column-scan) | (clean for Pattern 5 — R2 ea4f0752: even other column-scan ops are 0%; the fault is cumsum-SUM-specific, tied to its partial-sum carry chain) |
| sqrt / log / domain-limited | 2 |
| softmax / gelu / any compute-role op under concurrent-SDMA multi_stream | 7 |
| any op under multi_stream | 3 |

## By dtype

| dtype | Pattern IDs |
|-------|-------------|
| bfloat16 | 5 (real fault exposed), 0, 1 |
| float16 | clean for Pattern 5 (round_008 cumsum fp16 = 0%) |
| float32 | clean for Pattern 5 (masks the accumulator fault) |
| any (signed) | 2, 3 |

## By Execution Mode

| Mode | Pattern IDs |
|------|-------------|
| single | 5 (deterministic, real-fault surface) |
| multi_stream (≥5 cube) | 0 (INVALID) |
| multi_stream (2–3, signed/normal input) | 3 (INVALID) |
| multi_stream (uniform input) + concurrent sdma_copy | 7 (INVALID — per-card probabilistic whole-tensor nondeterminism) |
| multi_stream (uniform input) | clean for 3 |
| power-iter loop | 1 (INVALID) |
| fwd_bwd | (lower priority — confounded; not a known pattern trigger) |

## By Reality (artifact vs real fault)

| Class | Pattern IDs |
|-------|-------------|
| FALSE POSITIVE (artifact — fails on every card) | 0, 1, 2, 3, 7 |
| DIAGNOSTIC (how-to-tell / how-to-hunt, not a config) | 4, 6 |
| REAL FAULT (device-specific, control passes) | 5 |

## By Trigger-Narrowness (how shape/dim/repeat gate a real fault) — NEW dimension

For real faults (Pattern 5), the trigger is NARROW: most configs do NOT fire. This
table lets a generator check "will my candidate config likely trigger Pattern 5?"
Read together with Pattern 5's structured `trigger_recipe`/`key_axes`/`negative_cases`
block in `global_fault_patterns.md`.

| Constraint | Required value | Violators → 0% |
|------------|----------------|----------------|
| (P5 cumsum) dtype | bfloat16 | fp32, fp16 |
| (P5 cumsum) scan dim | dim=1 | dim=0 |
| (P5 cumsum) operator | cumsum | sum, prod, cummax, cummin (R2 ea4f0752: cummax & cummin both 0% — cumsum-SUM-specific) |
| (P5 cumsum) shape rows | ≥14336 (threshold 12288<T≤14336; 2026-06-25 blind R3: 10240 & 12288 clean, 14336 5.5%; RE-CONFIRMED 2026-07-16 ea4f0752 R2: 12288=0%, 14336=9.6%) | square [8192,8192]; 10240, 12288 |
| (P5 cumsum) min_repeat | ≥300 | low repeat misses (~5%/call) |
| (P5 matmul) dtype | bfloat16 | fp32 |
| (P5 matmul) shape | [8192,8192]² square (2026-06 active period) | K=16384, N=16384 non-square — **BUT long-K [8192,16384]×[16384,8192] FIRED 1.8% in rebuilt docker 2026-07-15 (R11), env-dependent** |
| (P5 matmul) min_repeat | ≥3000 | low repeat misses (~1.6%/call + burst) |
| (P5 matmul) **input sparsity** | **zf~0.05 = ~100%/run PEAK detector** (R17 1500/1500); zf0.01-0.15 ~13-30%; zf0.5-0.9 ~1.3% — NON-MONOTONIC (a little ~5% sparsity is best; field prior refined R16-R18) | dense inputs (zf~0) — 0%, the 6-session blind spot |
| (P5 matmul) trials | ≥3 independent processes | single trial can be 0/3000 (burst) |
| (P5 **bmm**) **input sparsity** | **A-DENSE × B-SPARSE zf~0.05 = 6.3% (3/3 procs) PEAK** (R4 2026-07-20, `bmm [4,8192,16384]×[4,16384,8192]`) — OP-SPECIFIC, ≠ matmul's both-sparse peak. both-sparse = 3.3% (worse); A-sparse×B-dense = 0% | both-sparse (suboptimal for bmm); A-side sparsity alone (B-side driven: P(0/300\|6.3%)≈5e-9) |
| (P5 bmm) trials | ≥3 independent processes | single proc can be 0/100 at ~3% bursty rate (R3 B1=0/100, R4=10/300) |
| (P5 **gmm**) dtype | bfloat16 | fp32 (same as matmul) |
| (P5 gmm) call | `torch.ops.npu.npu_grouped_matmul(xs,ws,group_type=-1,split_item=0)` (list-of-tensors; bit-exact = per-group matmul) | matmul/bmm (different op) |
| (P5 gmm) shape | 1grp [8192,16384]×[16384,8192] = 40% (180/450); 4grp×[2048,16384]=4.9%; 8grp×[1024,16384]=4.7% (3/3 procs each) | dense gmm (0/450 — sparse amplifier is input-sparsity) |
| (P5 gmm) input sparsity | zf~0.05 both-sparse (same as matmul; GMM routes through the standard GEMM kernel) | dense |
| (P5 **baddbmm**) | CLEAN 0/359 at bmm-optimal A-dense×B-sparse recipe | fused aclnnBaddbmm ≠ bmm kernel (P(0/359\|6%)≈1e-10); OPEN both-sparse re-test |
| (P5 mm/addmm/linear/einsum) | all FIRE via GEMM kernel (mm 12%, addmm 8.9%, linear 6.4%, einsum 4.7%, col13=1.000) | — |

---

## How to Update (after a machine converges)

When `references/global_fault_patterns.md` gains or changes a Pattern, mirror
the change here so the index stays queryable. Steps:

1. **For a NEW pattern** (e.g. Pattern 6): add its ID to every relevant row
   above (its hardware unit, operator family, dtype, mode, reality class).
   Add a row to a table only if the key is genuinely new.
2. **For a CHANGED pattern** (e.g. Pattern 5 expanded to a new dtype): move /
   add its ID across the affected tables.
3. **Never invent an ID here that has no narrative entry** — this file points
   only at documented patterns. If you need a new entry, write the narrative
   in `global_fault_patterns.md` first, then index it here.
4. **Append to the Update Log** below with the date + one-line change.

## Update Log

| Date | Machine | Change |
|------|---------|--------|
| 2026-06-24 | 910B2C-SN1023C5679668 | Initial index created from existing Patterns 0–5 (back-filled; the file had been referenced by SKILL.md §4.2 since 2026-06-08 but never created). |
| 2026-06-24 | 910B2C-SN1023C5679668 | round_008 localization: added Pattern 6 (hunt methodology); added "By Trigger-Narrowness" dimension (shape/dim/repeat gates); fixed fp16 row (round_008 = clean) and sum/prod row (clean ⇒ cumsum scan-specific); added Pattern 5 structured trigger_recipe/key_axes/negative_cases block in the narrative. |
| 2026-06-25 | 910B2C-SN1023C5679692-dev2 (= ...668, same board SN 1023C5679692) | Fresh blind re-localization (session 20260625_655cd60b, R1-3, control=device0): Pattern 5 Surface B fully re-confirmed. col mod16==13 reproduced at **100%** (R2+R3). Row-threshold pinned to 12288<T≤14336 (12288/10240 clean, 14336 5.5%). dim=0 confirmed clean. **Refinement:** cumsum row band is fixed-within-process/drifts-between-process (0.417×M this process vs 0.875×M prior) — analogous to the matmul per-process column drift, previously documented only for Surface A. Distribution-agnostic (normal+uniform). No new pattern added. |
| 2026-07-15 | 910B2C-SN1023C5679692-dev2 | Fresh blind dormant re-probe (session 20260715_96870698, 5 rounds, control=device0, did NOT reuse prior results): Pattern 5 DORMANT — 0 device-specific across ~21,970 runs (cumsum bf16 dim=1 detector 0/~4500, matmul bf16 detector 0/~12500); 3rd consecutive dormant session. **New Pattern 7 added** (concurrent-SDMA multi_stream whole-tensor nondeterminism): softmax (R3, 100% NaN both cards) and gelu (R4, 100% on healthy device0 / 0% on faulty device2 — per-card probabilistic) under a 2-stream sdma_copy+compute config. Indexed Pattern 7 under (algorithmic) HW, softmax/gelu operator family, multi_stream+concurrent-SDMA mode, and FALSE-POSITIVE reality. Methodology note added: multi_stream+SDMA is an UNRELIABLE wake vector (defeats the control delta); single-mode high-rep detectors are the trustworthy signal. |
| 2026-07-16 | 910B2C-SN1023C5679692-dev2 | Pattern 5 PARTIAL RESURFACE in rebuilt docker (session 20260715_e433f29f, control=device0): rounds 1–10 optimized (cols=2048) = 0 (long-K case dropped, missed it); R11 faithful verbatim round_008 repro FIRED matmul [8192,16384]×[16384,8192] bf16 = 36/2000 (1.8%) device-specific, pinned col=6845 (≡13mod16), O(2) — a NEW long-K surface that was a documented negative_case in 2026-06 (env-dependent). R12/R13/R14 re-confirmation (18 procs cold+warm) = 0 ⇒ process-level intermittent (1/~19), not reproducible on demand. cumsum Surface B stayed dormant. No new pattern ID; long-K resurface noted under Pattern 5 Surface A + negative_cases flagged env-dependent. LESSON indexed: negative_cases are priors not ground truth (see SKILL.md §0.3 + references/glossary.md). |
| 2026-07-16 | 910B2C-SN1023C5679692-dev2 | Pattern 5 RELIABLE REPRODUCER — sparse-input amplifier (R16, field prior validated): sparse_uniform matmul fires 3/3 procs ~1.2-1.3% vs dense ~0.1-0.3%/1-of-22. Indexed under (P5 matmul) input-sparsity row in Trigger-Narrowness. Root cause of blind spot: skill sampled only dense inputs; sparse now wired into harness/explorer/templates/glossary. deterministic_instance_id fixed to include distribution_params. |
| 2026-07-16 | 910B2C-SN1023C5679692-dev2 | zf sensitivity curve (R17+R18): non-monotonic, peak zf~0.05=~100%/run (refines sparse prior: ~5% sparsity is the near-perfect detector). Updated (P5 matmul) input-sparsity trigger-narrowness row. |
| 2026-07-16 | 910B2C-SN1023C5679692-dev2 | Pattern 5 cumsum Surface B — 2nd INDEPENDENT reproduction same day (session 20260716_ea4f0752, control=device0, blind — corroborates 360e8534; Pattern-6-L5 confidence). R1 3-proc: 67/1230=5.45% dev-specific, col≡13mod16 100%, row band ~0.50×M, dense=sparse 6.67% (re-confirms amplifier matmul-only). **R2 NEW — scan-specificity RESOLVED: cummax [16384,2048] bf16 dim=1 = 0/250, cummin = 0/250 (both column-scan, both clean) ⇒ fault is cumsum-SUM-specific, not a generic scan accumulator.** R2 also re-confirmed row threshold 12288=0%→14336=9.6% (matches 2026-06-25 pin). Fixed stale structured `key_axes`/`negative_cases` (said ≥16384 rows → now ≥14336) + added cummax/cummin to clean list + operator-family/trigger-narrowness rows. Open questions (threshold, cummax/cummin) CLOSED. |
| 2026-07-20 | 910B2C-SN1023C5679692-dev2 | Pattern 5 Surface A EXTENDED to `torch.bmm` (session 20260720_aae9f6b8 R3+R4, control=device0): `bmm [4,8192,16384]×[4,16384,8192] bf16` fires device-specific, 100% Pattern 5 signature (col≡13mod16, max_abs 1.75-5.16, sparse). CUBE Surface A op family now {matmul, bmm}. **NEW — op-specific sparse amplifier:** bmm peak = A-DENSE × B-SPARSE zf~0.05 (6.3%, 3/3 procs), NOT both-sparse (3.3%) — opposite of matmul; B-side driven (A-sparse alone 0/300). Added (P5 bmm) input-sparsity + trials rows to Trigger-Narrowness. bmm already listed in the matmul/mm/bmm/addmm/linear operator-family row. Same session also: matmul prior refined (zf~0.05 ran ~10% not ~100%, session-dependent); cumsum Surface B dormant (0/2300); cumprod INCONCLUSIVE (0/2300, cumsum-dormant window, historical negs invalid) — OPEN for cumsum-active re-test. |
| 2026-07-27 | 910B2C-SN1023C5679692-dev2 | Pattern 5 Surface A EXTENDED to `npu_grouped_matmul` (GMM) + GEMM-kernel variant sweep (session 20260727_6094618c round_001, control=device0, unattended, 3 procs × ~150 reps, fault ACTIVE). GMM CONFIRMED firing (answers "does GMM excite?"): 1grp 40%, 4grp 4.9%, 8grp 4.7% (3/3 procs), col≡13mod16 100%, device0 0/450. Each GMM group routes through the standard matmul-GEMM kernel (verified bit-exact). GEMM-kernel variants mm/addmm/linear/einsum all fire (4.7-12%). **baddbmm CLEAN 0/359** ⇒ fused aclnnBaddbmm ≠ bmm kernel (kernel-specificity). Dense gmm + conv2d + fp32 clean. Updated operator-family row (gmm/einsum firing; baddbmm clean row added) + Trigger-Narrowness (gmm + baddbmm + mm/addmm/linear/einsum rows). CUBE Surface-A op family now {matmul, bmm, gmm, mm, addmm, linear, einsum}; baddbmm = fused-kernel exception. |
