# Field report: Qwen3 training first scene -> pressure case derivation (2026-12-14, device2)

## First scene (real workload, fingerprinted)

- Model: Qwen3 130M (4L, hidden 1024, head_dim 128, inter 3072, vocab 32768,
  seq 1024, batch 4, bf16, eager attn, AdamW 1e-5, fixed seeds, synthetic tokens)
- Detection: msprobe md5 scan (L1, statistics+md5) golden(dev0) vs target(dev2),
  then narrow-scope tensor forensic (`list=["linear.24","linear.17"]`).
- **First scene: step4 (narrow run) / step8 x2 (scan run),
  `Functional.linear.24.backward.output.1` = L3 o_proj grad_W [2048,1024] bf16**
- Fingerprint: 128 bad elems, **100% col==13 mod16** (cols 541,605,717,733,765),
  rows uniform mod16 in contiguous 16-row blocks (M-tiles), golden ~1e-4 ->
  garbage O(1) (max 2.39). Matches lane-13 signature exactly.
- Trigger: kernel form mm(act^T[2048,4096], grad_out[4096,1024]) (MatMulV2,
  aclnnMatmul_MatMulCommon_MatMulV2, per msprof). B operand = grad_out carries
  **7253 natural exact zeros, 14 at canonical hot spots (k==2 mod16, j==13 mod16)**
  — same dose class as the 16-zero directed detector. act has 0 zeros.
- Impact: corrupted grad_W enters AdamW (grad-scale masked by 1/sqrt(v), update
  stays ~lr -> no loss jump, silent drift); weights poisoned from next step;
  943/1183 tensors diverge within 3 steps.

## Derivation results (the important part)

| level | repro | result |
|---|---|---|
| op geometry | torch.mm([2048,4096],[4096,1024]) bf16 + 16 directed zeros (NN and TN layouts, sigma_B 7.7e-6 and 1.0) | **0/200 each** |
| module | nn.Linear(2048,1024).backward with zero-injected grad_out, k in {0,2,13,15} | **0/100 each** |
| dispatch check | msprof of module repro: SAME binary MatMulV2, SAME shapes "4096,2048;4096,1024", ND, bf16 | dispatch identical |
| session gate | canonical min_c16 [8192,8192] bookends interleaved | 14/200, 6/100, 3/100 — session hot |
| workload | full mini-Qwen3 training, narrow dump | **fires ~1-2 events / 12 steps** (3/3 runs) |

**Conclusion (REVISED 2026-12-14 evening after re-examination)**: the initial
"op-level repro is NULL" verdict was an artifact of detector construction, NOT
a property of the fault. Three construction flaws were identified and corrected:

1. **Sync-heavy loop**: per-call `torch.any(g!=r)` forces D2H sync -> queue
   drains -> kernel wall-time inflates (392us vs 267us tight / 197us in
   training) and firing is depressed. Tight loop with device-side flag
   accumulation restores firing. (KB repro_bmm.py already documented
   "no D2H sync -> high trigger rate"; the first repro deviated from it.)
2. **Over-dosing**: zero GRIDS with many k per j-column (16k x 15j, 16k x 64j)
   give 0/200 — dense zeros idle the defective leaf. SPARSE zeros (single k
   per j-column, k==2 mod16) fire (~3.5%/call). "Sparse NECESSARY" confirmed
   at V2-gradW geometry.
3. **Hot-window shift**: the defective resource serves an (M,N)-tile window
   that moves across sessions — training event fired N-tiles 33-47 (cols
   541-765) with bad rows in M-tiles 120-122; later sessions fire N-tiles
   0-15 with rows in M-tiles 24-42. Zeros targeted at a FIXED j-range can
   miss the live window entirely -> spread sparse zeros across ALL j-tiles.

Corrected detector: `repro/repro_qwen3_gradw.py` (single k=2, j=13+16m all
64 j-tiles, tight loop): dev2 5-7/200, col13_frac=1.0; dev0 0/200.
Exact-tensor replay of the training operands also fires (2/200, col 29).
The workload-context theory is downgraded to: context mainly shifts the
hot window/potency, not the fundamental requirement; the op-level repro is
VALID when constructed correctly (sparse dosing, full-j coverage, tight loop).

## Methodology pitfalls discovered (msprobe on faulty card)

1. **Heavy tensor dump perturbs dev2**: full `.backward` dump (675 tensors/step,
   GB-scale) made dev2 diverge from step2-3 with pervasive ~0.4% run-varying grad
   noise (dev0: 0 diffs across reruns; dev2: 673/675). md5 scan and narrow-scope
   dumps do NOT perturb. Always validate dump-scope non-invasiveness via
   same-device rerun on the FAULTY card, not only on the healthy card.
2. cross_entropy forward output (fp32 scalar) has occasional 1-ulp reduction
   noise on BOTH devices (~1e-6); exclude it from md5 first-scene claims
   (noise floor established by healthy-vs-healthy compare).
3. AdamW masks grad-scale corruption: loss does NOT jump after a grad_W
   garbage event; loss monitoring alone would miss these SDC events entirely.

## Registered artifacts

- `repro/repro_qwen3_gradw_workload.py` — workload detector (weights-md5, K runs)
- Analysis dir: `/data02/zhang.sdc/sdc_agent/qwen3_first_scene/`
  (train_qwen3.py, README.md, scan_* / narrow_* dumps, compare CSVs,
  pressure_qwen3_gradw.py [null op-level repro, kept for reference],
  prof_qwen/ [msprof kernel list], prof_repro/ [dispatch match proof])
