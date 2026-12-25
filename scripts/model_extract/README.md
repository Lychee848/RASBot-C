# `scripts/model_extract/` — Phase M Model-to-Op Extraction Toolkit

Reusable, device-agnostic helper scripts for **Phase M** (`references/model_to_op_extraction.md`):
locating the First Scene / First Operator from model pressure-test / training records and
extracting minimal standalone operator-level pressure test cases.

| Stage | Script | Purpose |
|-------|--------|---------|
| M0 | `rank_device_proof.py` | Empirically prove `RANK` / `LOCAL_RANK` ↔ physical NPU mapping under `torchrun` (with tight-loop execution). |
| M0–M2 | `gen_msprobe_configs.py` | Generate `msprobe` JSON configs for Stage-1 lightweight MD5/statistics scan (including healthy self-control) and Stage-2 narrow-scope tensor forensic dump. |
| M1 | `compare_scan.py` | Batch `msprobe compare` across steps (single-card), excluding calibrated noise-floor APIs (e.g. `cross_entropy`), printing the FIRST SCENE candidate. |
| M1 | `compare_ranks.py` | Same-data DDP cross-rank MD5 compare; automatically creates the `proc0 -> rankK` symlink view required by `msprobe compare`. |
| M1 | `compare_groups_tol.py` | Cross-replica-group (sharded DDP / TP×PP) tolerance compare over `dump.json` `Norm`/`Max` stats; reports calibrated noise-floor percentiles and first fault-scale drift. |
| M2–M3 | `analyze_first_scene.py` | Raw-bit (FP-19-safe) tensor forensic analyzer for arbitrary tensor ranks (1D–4D+), single-card or multi-rank dumps: spatial `mod 16` histograms, tile blocks, magnitude, raw-bit XOR histogram, and optional input-operand exact-zero / distribution census. |
| M4 | `dispatch_map_sweep.py` | Sweep `(M, K, N) × (NN/TN)` matmul shapes under `msprof`, and parse `op_summary_*.csv` into a CANN-version-bound kernel dispatch map JSON. |
| M5 | `op_replay_template.py` | Exact-operand replay & synthetic ablation harness with validated golden (2 consecutive raw-bit-identical runs) and **tight-loop device-side flag accumulation** (zero per-call D2H sync). |
