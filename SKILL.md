---
name: npu-pressure-test
description: >
  Self-evolving NPU pressure test agent for fault detection on Huawei NPU hardware.
  Supports BOTH bottom-up evolutionary operator search (generate instances, run on faulty +
  healthy control NPU, track error rates, evolve top detectors, maintain global fault KB) AND
  top-down model-to-op pressure case extraction (Phase M: from model training/inference SDC
  experiment records or live faulty model runs, locate the First Scene / First Operator via
  msprobe or lightweight instrumentation, confirm physical kernel dispatch, run exact replay +
  factor ablation + escalation ladder, and distill standalone operator-level reproducers).
  Triggers on: 压测, NPU故障, 算子检测, npu burn, 硬件故障, 静默计算错误,
  CUBE故障, VECTOR故障, SCALAR故障, 压力测试, 故障机器压测, 算子搜索, NPU fault pattern analysis,
  模型压测提取算子用例, 第一现场, 第一算子, msprobe, mindstudio-probe, PrecisionDebugger,
  训练分叉定位, 模型训练静默错误, DDP故障定位, replay消融, kernel dispatch map, model-to-op extraction.
---

# NPU Pressure Test Self-Evolving Agent

Orchestrate a bidirectional pressure test system on faulty Huawei NPU hardware:
1. **Bottom-up evolutionary search (Phase K → Phase 0 → Phase 1–4)**: discover the operators and
   execution patterns with the highest silent-computation-error detection rate from scratch or from
   document-grounded principles.
2. **Top-down model-to-op extraction (Phase M: M0 → M6)**: starting from model-level pressure-test,
   training, or inference SDC experiment records (single-card, DDP, TP×PP, or serving), locate the
   **First Scene** and **First Operator/Primitive**, isolate the minimal standalone operator-level
   reproducer via exact replay + ablation + escalation ladder, and register it into the skill's KB
   (optionally handing off to Phase 1–4 for rate amplification and minimal-case shrinking).

## Core Principle

Hardware faults in NPU units (CUBE, VECTOR, SCALAR, L1, L2, MTE) cause silent computation errors —
programs execute normally but produce incorrect results. The goal is to find the operator and execution-mode
combinations that most reliably expose the specific fault on a given machine, then record those patterns
as reusable knowledge for future machines.

## Autopilot Mode (attended vs unattended runs)

A pressure test is many rounds long and each round can run for minutes to hours.
The user cannot babysit every decision point. **Autopilot mode** controls whether the
workflow WAITS for the user or ADOPTS Claude's recommended option and proceeds on its own.

**State** (persisted at `scripts/../_state/autopilot.json`, survives across sessions):
- **OFF (default)** — every decision point below (§1.3 confirm test cases, §3.4 present+ask,
  §4.1 steering) **WAITS for the user indefinitely**. No timeout. Identical to the original behavior.
- **ON** — every decision point **adopts Claude's recommended option immediately** and proceeds,
  without waiting. The user may interrupt at any time.

**There is intentionally NO timeout fallback.** OFF means "wait forever", ON means "don't wait".
The choice is explicit and user-owned, never guessed by a timer.

**Toggle** (either works):
- **Up-front ask**: §0.1.5 asks the user attended vs unattended once, right after the environment is
  verified, so the mode is set before any test cases run (no need to remember a CLI flag).
- Slash commands: `/npu-autopilot-on`, `/npu-autopilot-off`, `/npu-autopilot-status` (sibling skills) —
  usable at ANY time mid-run to flip the mode.
- Argument to this skill: `/npu-pressure-test autopilot=on` (or `autopilot=off`) — a one-shot override
  for THIS invocation; parse it from the skill `args` in Phase 0.0 and call
  `scripts/autopilot_config.py --on/--off` to apply, so the persisted state reflects the user's intent.
  (If given, §0.1.5 skips its ask and just confirms this state.)
- Check state in any orchestration step with `scripts/autopilot_config.py --state` (prints `on`/`off`),
  or `python -c "import sys;sys.path.insert(0,'scripts');import autopilot_config as a;print(a.is_enabled())"`.

**The "recommend-then-gate" pattern (MANDATORY at every decision point).** Every place this skill
would ask the user, Claude MUST first form an EXPLICIT recommendation (the option + a one-line reason),
then gate on autopilot:
- **autopilot ON**: state the recommendation in one line, execute it, log it, proceed. Do NOT call
  AskUserQuestion. Do NOT block.
- **autopilot OFF**: present the recommendation, then use `AskUserQuestion` with the recommended option
  as the FIRST choice (labeled "(Recommended)"), and WAIT.

**Automatic stop conditions (apply in BOTH modes, so an unattended run cannot loop forever):**
1. **Convergence** — the three criteria in §3.3 met for 5 consecutive rounds → STOP (declare converged).
2. **Max-rounds cap** — `MAX_ROUNDS = 10` (default; override via `/npu-pressure-test max_rounds=N`).
   If the round number would exceed `MAX_ROUNDS` without converging → STOP and hand control back to
   the user (report status; ask whether to raise the cap or stop). This bounds resource use even if a
   fault never stabilizes.
A converged stop or a max-rounds stop is final until the user explicitly resumes.

## Workflow Overview

```mermaid
graph TD
    PM["Phase M · Model-to-Op Extraction (top-down entry)<br/>M0 baseline/triage → M1 scan → M2 primitive+narrow dump<br/>→ M3 structure → M4 msprof dispatch → M5 replay/ablation/ladder → M6 register"]
    PK["Phase K · Knowledge pipeline (round-0, once)<br/>knowledge_base → facts → principles → templates×operators"]
    P0["Phase 0 · Bootstrap<br/>env + operator catalog + user machine description"]
    P1["Phase 1 · Generate<br/>instances for this round"]
    P2["Phase 2 · Execute<br/>on faulty card + healthy control card"]
    P3["Phase 3 · Analyze<br/>per-case stats, fault patterns, convergence check"]
    P4{"Phase 4 · Decide<br/>converged?"}

    PM -. "field_report → KB" .-> PK
    PM -. "seed detector (optional amplify)" .-> P1
    PK --> P0
    P0 --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4

    P4 -- "NO (not converged)" --> U["4a · Steering input<br/>recommend-then-gate:<br/>autopilot ON = Claude's rec auto<br/>autopilot OFF = wait for user<br/>算子/HW 倾向 + 双生成器配比"]
    U --> EX["4b-explorer · explorer.py<br/>user guidance + 当轮算子结果<br/>→ explorer_instances.json"]
    U --> SD["4b-seed · 手写 seed_round(N+1).py<br/>人工挑选高价值定向用例<br/>→ seed_instances.json"]
    EX --> MG["4c · merge_instances.py<br/>去重合并 (seed 优先)<br/>→ 本轮 instances.json"]
    SD --> MG
    MG --> P1

    P4 -- "NO, but round ≥ MAX_ROUNDS" --> CAP["STOP — hand back to user<br/>(max-rounds cap, bounds unattended runs)"]
    P4 -- "YES (converged)" --> DONE["update global history + git commit<br/>then STOP"]
```

**Choosing the entry point:**
- Start at **Phase M** when you have a **model-level pressure test, training, or inference SDC
  experiment record** (logs, dumps, profiling, or a live failing model workload) and want to extract
  a standalone operator-level pressure test case.
- Start at **Phase K → Phase 0 → Phase 1–4** when you have a suspected faulty card and want to
  discover, evolve, or amplify operator-level detectors bottom-up.
- Both paths share the same KB (`repro/`, `knowledge_base/field_reports/`,
  `references/global_fault_patterns.md`, `references/glossary.md`) and reinforce each other: Phase M
  writes field reports and seed reproducers that feed Phase K and Phase 1–4.

**The dual-generator loop (NOT-converged branch).** After Phase 3 judges a round
NOT-converged, the next round's instances are produced by **two generators in parallel**,
then merged:

- **4a · User steering input** — collect the user's算子/硬件倾向 (e.g. "加大 VECTOR 核压力",
  "侧重 matmul 算子") AND the split between the two generators (e.g. explorer 15 + seed 5).
- **4b-explorer · `explorer.py`** — combines the user's hints with the current round's
  per-operator error rates / top detectors / fault patterns (via its 5-strategy weighted
  ensemble) → `explorer_instances.json`.
- **4b-seed · hand-written `seed_round(N+1).py`** — Claude writes a new seed generator
  (reusing the existing `inst()` + `deterministic_instance_id` pattern) for the cases that
  need deliberate human judgement — targeted reproducers in the spirit of round_005.
- **4c · `merge_instances.py`** — dedups and concatenates both sets (seed wins on
  collision) → this round's `instances.json`, which Phase 1 then confirms and Phase 2 runs.

The first round (Phase 1.1) uses **only** a hand-written seed; the dual-generator path
applies to every subsequent NOT-converged round.

**The knowledge pipeline (Phase K, round-0 foundation).** Before the first round, the
skill distills a user-supplied raw document base (`knowledge_base/` — papers, design
docs, hardware specs, field reports, in original pdf/docx/latex form) through three
stages: **K.1** fact-extractor subagents pull *objective facts* (mechanism statements,
no case design) into `knowledge/facts/`; **K.2** the orchestrator derives *case-design
principles* (fact → mechanism chain → what physical quantity to maximize) into
`knowledge/principles/`; **K.3** instantiates principles along three dimensions —
*pattern* (temporal structure: single/serial/parallel, continuous vs paced dispatch) ×
*operator object* (native / fused / complex / custom kernels) × *input spec* (shape
family, dtype, distribution) per `references/case_templates.md` — as design input for
the seed generators. Every instance stays traceable: doc → fact → principle →
D1×D2×D3 → `inst()`.
If `knowledge_base/` is empty, Phase K is skipped and the skill falls back to priors
from `references/` + `global_history/` only.

## Phase 0: Environment Bootstrap

### 0.0 Parse Skill Args (autopilot + max_rounds overrides)
At the very start of a `/npu-pressure-test` invocation, parse the skill `args` for these optional
override tokens (whitespace-separated):
- `autopilot=on` / `autopilot=off` → one-shot toggle: run
  `python scripts/autopilot_config.py --on|--off` so the persisted state matches the user's intent
  for this run. (The slash commands `/npu-autopilot-on`/`-off` do the same thing persistently.)
- `max_rounds=N` → set the round cap for THIS run to N (default 10). Remember it for the §3.3 cap check.
Also record the faulty device id if given as a bare integer (e.g. `device7` → `--device-id 7`).
Remember whether an `autopilot=` arg was given: if it was, §0.1.5 will skip its up-front ask and just
confirm this state; if it was NOT, §0.1.5 asks the user attended vs unattended. **Crucially, the ONLY
skip condition is this explicit `autopilot=` arg — do NOT read the persisted `_state/autopilot.json`
state and treat it as the user's intent.** A leftover `on`/`off` from a prior session is never a reason
to skip the ask. (Do not print the final autopilot state here — that happens in §0.1.5 after the mode
is actually decided.)

### 0.1 Verify Environment
Run the following checks:
- Confirm `torch_npu` is importable and NPU device is visible
- Query HBM capacity via `torch_npu.npu.get_device_properties(0)` (device 0 only — this
  is a capacity sanity check, NOT the machine-identity source; do not copy the `-i 0` /
  device-0 index into the identity step below)
- Check for Huawei's official burn tool **MindCluster-AscendNPUBurn** (a.k.a. AscendNPUBurn,
  https://gitcode.com/Ascend/MindCluster-AscendNPUBurn) — its `ascend_npu_burn/` source ships
  production SDC-repro stress signatures (compute/bandwidth load + Silent Data Corruption detection)
  that make excellent seed cases. If a local checkout is present (e.g. as a sibling directory),
  mine it for reference test cases; otherwise reuse the signatures already ported into the
  co-located `seed_roundN.py` generators under past sessions'
  `results/<machine_id>/session_*/round_NNN/` (never `scripts/`, which holds only path-agnostic
  infrastructure — see §1.4).
- Identify machine identity from the **FAULTY device's** board serial number (NOT device 0's):
  ```
  npu-smi info -t board -i <faulty_device_id>   # → "Serial Number"
  ```
  Board SN is **per-card** (device0, device2, device4 each have different SNs on the same
  server), so the SN must come from the card actually under test — the faulty device id
  parsed in §0.0. Form the machine id as `<chip>-SN<serial>-dev<faulty_device_id>`
  (e.g. `910B2C-SN1023C5679692-dev2`). The `-dev<N>` suffix self-documents which card the
  results belong to. **NEVER read device 0's SN as the machine id** — that was a prior bug
  that stored device2 results under device0's SN directory, scattering one machine's results
  across wrong-named folders. Create `results/<machine_id>/`.
- **Establish the session directory** for THIS conversation. Every Claude session gets its own
  subtree so results from different conversations never collide. The dir name is
  `session_<YYYYMMDD>_<sid8>` where `<sid8>` is the first 8 hex chars of `$CLAUDE_CODE_SESSION_ID`
  (injected by the harness). Use `scripts/session_paths.py` to compute it:
  ```
  SESSION=results/<machine_id>/session_$(date +%Y%m%d)_${CLAUDE_CODE_SESSION_ID:0:8}
  mkdir -p "$SESSION"
  ```
  All round outputs for this conversation go under `$SESSION/round_NNN/`. (Below, `$S` is shorthand
  for this session dir.) Pre-isolation historical rounds live under `session_legacy/`.

### 0.1.5 Ask Attended vs Unattended (one-time, up front)
**Right after the environment + machine identity are confirmed (end of §0.1), explicitly ask the
user ONCE whether this run is attended or unattended** — before any test cases are generated. This
lets the user pick the mode up front instead of either (a) remembering to pass `autopilot=on` on the
command line, or (b) discovering at the first decision point that they must confirm each step.

This is a **standalone configuration question, NOT a recommend-then-gate decision point** (it has no
"recommended" option — present it neutrally). Use `AskUserQuestion` with two options in this order:
- "Attended (confirm each step)" — sets autopilot OFF (the default)
- "Unattended (auto-proceed)" — sets autopilot ON

Apply the choice immediately via `python scripts/autopilot_config.py --on|--off` so the persisted
state reflects it, then print `scripts/autopilot_config.py --status`.

**If the user chose Unattended (autopilot ON): ask for the max-rounds cap next.** An unattended run
loops autonomously until convergence (§3.3) or the `MAX_ROUNDS` cap, so let the user set that bound up
front rather than silently inheriting the default. This is another standalone configuration question
(present the default neutrally as the first option). **Skip the ask if an explicit `max_rounds=N` skill
arg was already given in §0.0** — honor that value instead. Otherwise use `AskUserQuestion`, e.g.:
- "10 rounds (default)" — `MAX_ROUNDS = 10`
- "5 rounds" — `MAX_ROUNDS = 5`
- "20 rounds" — `MAX_ROUNDS = 20`
(the user may choose "Other" to type any N). Remember the chosen `MAX_ROUNDS` for the §3.3 max-rounds
cap check for THIS run. **In attended mode, skip this ask entirely** — the user is in the loop every
round and can stop at will, so the default `MAX_ROUNDS = 10` applies unless overridden via `max_rounds=N`.

**ALWAYS ask unless an explicit `autopilot=` skill arg was given on THIS invocation.** The up-front
ask is mandatory: it fires on every run, regardless of whatever mode is currently persisted in
`_state/autopilot.json`. The persisted state is NOT a skip condition — do NOT read it and silently
inherit or override it. The ONE and ONLY thing that skips the ask is an explicit `autopilot=on` or
`autopilot=off` token passed in the skill `args` (a deliberate per-invocation choice the user typed
themselves); if that was given, honor it and just confirm the state instead of asking. Concretely:
- `autopilot=` arg present  → apply it, confirm, DO NOT ask.
- no `autopilot=` arg        → ALWAYS ask (attended vs unattended), even if the persisted state
                               is already `on` or already `off`. Never skip by reading the state.
(If a previous session left autopilot `on` and this session does not pass `autopilot=on`, you must
still ask — the user may well want attended this time.)

**Mid-run changes remain available at any time** in BOTH directions: the user may interrupt any
decision point to flip the switch, or run `/npu-autopilot-on` / `/npu-autopilot-off` at any moment.
The up-front ask sets the initial mode only; it does not lock it. (If autopilot is ON at a decision
point and the user wants to take over, they simply say so — re-read §"Autopilot Mode".)

### 0.2 Collect User Machine Description
Ask the user to describe the faulty machine:
```
这台故障机器有什么已知信息？
- 已知的故障现象或报错特征
- 怀疑的故障硬件单元（CUBE/VECTOR/SCALAR/L1/L2/MTE）
- 之前做过的测试和结论
- 其他任何相关信息
```

Parse the user's description into structured guidance:
- Mark suspected hardware units as high-priority targets
- Record any known failure signatures (specific dtypes, shapes, modes that previously showed errors)
- Use this as a prior for exploration strategy weight initialization

### 0.3 Load Global Knowledge
- Read `references/glossary.md` FIRST — the controlled vocabulary for this skill's terms
  (golden / mismatch / sparse / pinned / mod / control / device-specific / FAULT SUSPECT /
  marginal resource / M·K·N …). Use these terms precisely in output; define any uncommon
  term on first use. This is where terminology is centrally managed — add new terms here.
- Read `references/global_fault_patterns.md` for historical fault patterns (full narrative)
- Read `global_history/fault_pattern_index.md` for the pattern→{hw_unit, operator family, dtype,
  mode} inverted index — a fast reverse-lookup of which known patterns a candidate test case hits
- Read `global_history/operator_error_rates.json` for cross-machine operator statistics
- If `knowledge/facts/FACT_INDEX.md` and `knowledge/principles/PRINCIPLES.md` exist
  (Phase K has run), read them as the **document-grounded priors**: principles are the
  primary design input for Phase 1.1 / 4b-seed; facts back every principle's rationale.
- If `results/<machine_id>/` exists with prior rounds, load the most recent round summary.
  Prior rounds live under per-session dirs (`session_<date>_<sid8>/`) and/or `session_legacy/`;
  use `scripts/session_paths.py:latest_session_dir()` to find the newest session and read its
  `machine_summary.md`.

**⚠️ Historical knowledge is a PRIOR, not ground truth (read it as guidance, never as dogma).**
The accumulated patterns / `trigger_recipe` / `negative_cases` / error rates were measured under a
specific (software-stack, docker, time, thermal) state and are **environment-dependent**. A config
recorded as a `negative_case` (0%) CAN fire in a rebuilt docker / different session — this was
observed directly: session `20260715_e433f29f` fired 36/2000 device-specific on `matmul
[8192,16384]×[16384,8192]` bf16, a shape the knowledge base explicitly listed as a long-K
**negative case**. Therefore:
  1. Treat `negative_cases` / `best_config` / recorded rates as **design priors** (good starting
     point, sharp detectors to reuse), NOT as a closed set of what can/cannot trigger.
  2. When a NEW environment (rebuilt docker, driver/torch_npu version change, new session) is under
     test, **re-verify live** — include a faithful reproduction of prior firing cases at full rep,
     AND keep some shapes the priors call "negative" in the sweep, because the fault's trigger
     surface can SHIFT (a clean-then path can become hot, or vice-versa).
  3. Never let the priors cause you to DROP a historically-tested case from a faithful reproduction
     for "efficiency" — doing so missed the resurfaced fault above (optimized cols=2048 rounds = 0;
     the verbatim round_008 repro that kept the long-K case = the one that fired).
  4. When a firing CONTRADICTS a recorded prior, update the prior (note the env where it now fires)
     rather than discarding the new observation.

### 0.4 Build Operator Catalog
- Run `scripts/operator_discovery.py` to enumerate available torch_npu operators
- Cross-reference with `references/operator_hw_mapping.md` to tag operators by hardware unit
- Tag operators that appear in MindCluster-AscendNPUBurn's `ascend_npu_burn/` (if locally available) as "known test patterns"
- Output: a complete operator catalog with hardware-unit annotations

## Phase K: Knowledge Pipeline (round-0 foundation — knowledge_base → facts → principles → case design)

Runs **once at round-0 startup** (before Phase 1), and re-runs incrementally whenever
`knowledge_base/` changes. Purpose: give case design a **document-grounded** starting
point — physical/architectural facts from the user's own materials, distilled into
design principles, then instantiated as concrete instances. Four stages:

```
K.0 inventory ──► K.1 fact extraction ──► K.2 principle derivation ──► K.3 case construction
 (script)          (subagent, objective)    (orchestrator, reasoning)   (templates × operators)
```

**Empty-KB fallback.** If `knowledge_base/` has no supported documents, print one line
("Phase K skipped: knowledge_base empty — using references/ + global_history priors
only") and continue to Phase 1. Phase K must never block a run.

### K.0 Inventory

```
python scripts/kb_inventory.py
```
Scans `knowledge_base/` (categories = top-level subdirs: papers / design_docs /
hardware_specs / field_reports / …), hashes every doc (sha256), classifies each as
new / changed / unchanged vs the last inventory, builds text caches for docx (pandoc
or python-docx) under `knowledge/extracted_text/`, and writes
`knowledge/kb_inventory.json`. Re-runs are incremental: only new/changed docs go
through K.1; a changed doc's old fact cards are flagged `facts_stale` and re-extracted;
a removed doc's cards are marked source-missing (kept, not deleted).

### K.1 Fact extraction (subagent — objective facts ONLY)

For each new/changed doc, spawn a **fact-extractor subagent** (Agent tool; batch small
docs, one agent per large doc). Inputs: the doc path + its `text_cache`/`extract_method`
from the inventory (pdf → Read by page ranges; latex/txt/md → Read directly; docx →
read the cache). Output: fact cards at `knowledge/facts/<category>/<doc-slug>.md`
(card schema: `knowledge/facts/README.md`), then rebuild `knowledge/facts/FACT_INDEX.md`.

Extraction contract (the subagent prompt MUST state all four):
1. **Objective facts only** — mechanism-level statements of what the document says
   (e.g. "di/dt transients lower Vmin via L·di/dt + IR drop"; "under high load and
   high concurrency, IR drop reduces effective supply voltage"). **No case-design
   content** — anything of the form "therefore test…" belongs to K.2, discard it here.
2. **Traceable** — every fact carries `source` (page/section) and `doc_sha256` from the
   inventory; never state what the doc does not say or directly imply.
3. **Quantitative when available** — copy numbers/formulas verbatim into `quantitative`.
4. **Contradictions kept** — conflicting facts across docs are both recorded, annotated
   `(conflicts with F-XXX-NNN)`; K.2 resolves or carries both hypotheses.

### K.2 Principle derivation (orchestrator reasoning)

Read all fact cards (via `FACT_INDEX.md` by relevance group), then derive **case-design
principles** into `knowledge/principles/PRINCIPLES.md` (schema + quick-view table:
`knowledge/principles/README.md`). Each principle: `derived_from` ≥1 fact IDs →
`mechanism_chain` (fact → failure path, e.g. di/dt → supply droop → timing-margin
shrink → silent error probability ↑) → `design_principle` (what physical quantity the
cases must maximize, e.g. "maximize load-current slew: workload on/off toggling,
multi-stream synchronized start/stop, idle→full-load steps") → `case_family_hints` +
`target_hw` + **`observable` (REQUIRED — the metric that must visibly move when the
principle's cases run: one of the npu-smi set `aicore`/`aivector`/`power`/`temp`/
`hbm_bw`, plus expected direction/magnitude and its baseline definition; this binding
is what lets Phase 3 tell "mechanism not realized" apart from "mechanism realized,
fault threshold not reached")**. No principle without fact backing. Principles are
**hypotheses**: later rounds confirm (raise confidence), validate-the-mechanism
(metric moved, no fault — still a positive signal), or falsify (mark deprecated,
keep the record) them — the three-signal write-back is defined in §3.2.5 and
`knowledge/principles/README.md`.

### K.3 Case construction (three dimensions — pattern × operator object × input spec)

Instantiate each active principle along the **three orthogonal dimensions** defined in
`references/case_templates.md`; every dimension's value is derived from the principle's
target physical quantity — no value without a rationale:

1. **D1 压测模式 (pattern)** — the temporal structure of stress: single-instance vs
   multi-case serial vs multi-case multi-stream parallel; continuous vs paced dispatch
   (workload on/off toggling, synchronized multi-stream start/stop). Transient-targeting
   principles require stepped/toggled structures; cumulative-targeting ones use
   continuous full pressure;
2. **D2 算子对象 (operator object)** — the stress carrier: torch native ops, fused
   ops (`torch_npu.npu_*`), complex ops (FA, Conv), or custom Triton/Ascend C kernels;
3. **D3 输入数据规格 (input spec)** — the intensity profile: shape families
   (large / wide-flat / tall-skinny / tile-aligned vs misaligned), dtype
   (bf16/fp16/fp32/int8), value distribution.

Filter by compatibility, dedup, the HBM 80% check, baseline pairing (every transient
case gets a same-D2/D3 continuous-dispatch baseline), and harness executability —
cases using extension fields (`dispatch` pacing, `custom_op`) require the harness
extension first, otherwise degrade to the nearest executable value with the downgrade
noted (§4–5 of `references/case_templates.md`). Each instance also registers
`observe_metrics` — the principle's `observable` metric(s) it is designed to move —
so Phase 2 records the per-instance `load_metrics` (harness `--monitor`) and Phase 3
can check expectation vs observation. The result is the **design input** for
Phase 1.1's `seed_round1.py` (and later rounds' 4b-seed): each `inst(...)` carries a
`# P-NNN / T-<D1>-<D2>-<D3>` comment, preserving the doc → fact → principle →
D1×D2×D3 → instance trace chain.

**Apply the recommend-then-gate pattern to the whole pipeline.** Before K.1 (which can
be expensive on a large KB), present the inventory summary + recommended scope
("extract all N new docs" vs a subset), then: autopilot ON = proceed; autopilot OFF =
`AskUserQuestion` and WAIT.

## Phase M: Model-to-Op Pressure Case Extraction (从模型压测记录提取算子级用例)

**When to enter:** the user supplies model-level pressure-test, training, or inference SDC
experiment records (logs, failure reports, `msprobe` dumps, `msprof` traces, or a live failing
model script — single-card, DDP, TP×PP, or serving) and wants to derive a minimal, standalone,
reproducible **operator-level pressure test case**.

Full step-by-step protocol, multi-card / inference details, case studies, and pitfall checklists
live in **`references/model_to_op_extraction.md`**; reusable scripts live in
**`scripts/model_extract/`**. Read `references/model_to_op_extraction.md` before starting Phase M.

### Four Mandatory Invariants
1. **Device-agnostic decoupling**: NEVER presuppose a known fault fingerprint, trigger carrier, or
   dose rule. Spatial geometry (`col%16`, `(row%16, col%16)`), bit-level XOR, and data/context
   triggers are **outputs** of M3/M5, not inputs.
2. **Three-fold conviction chain**: a divergence is a true **First Scene** ONLY when (a) healthy-card
   self-control passes / noise floor is calibrated, (b) all upstream inputs to the suspect primitive
   match golden (compute error, not propagation), and (c) error structure separates hardware corruption
   from reduction/comm noise.
3. **Replay-first, ablation-driven**: ALWAYS run **Exact Operand Replay** on the real dumped inputs
   BEFORE writing synthetic stimuli, then replace ONE factor at a time while keeping firing alive.
   Jumping straight to guessed synthetic recipes caused false `0/200` verdicts on real hardware.
4. **Five-point audit before declaring op-level NULL**: before escalating away from Level-0 op
   repro, verify (1) tight loop with device-side flag accumulation (ZERO per-call D2H sync),
   (2) `msprof` binary + shape + dtype + format/layout match, (3) sparse / non-overdosed trigger
   spread across ALL tile windows (guards against hot-window shift across sessions), (4) session
   active via bookend positive control, and (5) background/context load parity (SDMA / concurrent
   compute / idle-edge).

### M0 → M6 Execution Summary

- **M0 · Record Triage & Determinism Baseline**
  - Extract topology (single-card / DDP / TP×PP / inference), symptom class (remember **AdamW masks
    O(1) grad corruption via `1/sqrt(v)`**, so flat loss ≠ clean!), and whether background stress
    (e.g. concurrent matmul ~80% util) or single-card isolation was needed to reproduce.
  - Multi-card prerequisite: empirically prove `RANK`/`LOCAL_RANK` ↔ physical device/SN via
    `scripts/model_extract/rank_device_proof.py` (`ASCEND_RT_VISIBLE_DEVICES` re-indexes ranks).
  - Enforce CPU-side fixed RNG (`torch.Generator` on CPU → `.to(npu)`). Calibrate noise floor via
    **healthy self-control (×2)**:
    - *Single-card or same-data DDP*: require **bitwise MD5** agreement (exclude calibrated scalar
      reduction noise such as `cross_entropy` ~1e-6). Red line: if self-control fails, fix
      nondeterminism before continuing.
    - *Cross-run / cross-group distributed (sharded DDP / TP×PP)*: **FORBID bitwise MD5** (comm/opt
      ULP drift diverges weights from step1). Measure healthy-group×2 relative `Norm`/`Max` drift
      floor (~1e-6) and set threshold 3–4 orders above floor (e.g. `1e-2`).

- **M1 · Lightweight Full-Window Scan — First `(step, API)`**
  - *Primary (`msprobe`)*: wrap training step with `debugger.start()` / `stop()` / **`step()`**
    (missing `step()` overwrites everything into `step0/`). Generate configs via
    `scripts/model_extract/gen_msprobe_configs.py` (`task=statistics, summary_mode=md5`, KB/step).
    Compare with `compare_scan.py` (single-card), `compare_ranks.py` (same-data DDP; auto-creates
    `proc0` symlink view), or `compare_groups_tol.py` (cross-group tolerance).
  - *Fallback (no `msprobe` / long horizon / inference)*: lightweight per-tensor `.sum()` / CRC32
    forward+backward hooks; model/subgraph ablation (strip modules to locate failing block or
    context dependency); `msprobe diff_check` / `acc_check`; **self-check double-run hook** (compute
    target op twice on same input, dump on mismatch); or inference fixed-prompt prefill
    `hidden_states` capture (`max_new_tokens=0`).

- **M2 · Primitive Attribution (M2a) + Narrow Tensor Forensic Dump (M2b)**
  - **M2a (0 runs)**: expand suspect API into math primitives (e.g. `F.linear.backward` → `output.0`
    `grad_x` mm vs `output.1` `grad_W` mm). If I/O granularity isolates one primitive, attribution is
    free; only opaque fused kernels need an extra `msprof`/L2 split pass.
  - **M2b**: dump ONLY the attributed primitive with `task=tensor` + `list` substring filter across
    the **full step window** (firing step drifts per run; never dump only M1's single step).
    **Critical trap**: GB-scale full `.backward` dump can perturb a faulty card into pervasive
    run-varying noise even when the healthy card stays clean — ALWAYS verify dump non-invasiveness
    by running the narrow dump twice on the **faulty** card. Keep only the first-scene step `.pt`
    evidence; delete other steps.

- **M3 · Device-Agnostic Error Structure & Trigger Hypothesis**
  - Run `scripts/model_extract/analyze_first_scene.py --inspect-inputs` (raw-bit CPU comparison,
    FP-19-safe, supports 1D–4D+ single-card & multi-rank dumps, skips truncated `.pt` files).
  - Extract: (1) spatial geometry (`last_dim%16`, `row%16`, joint `(row%16, col%16)`, 16-wide M/N
    tile blocks), (2) magnitude + raw-bit XOR histogram (single-bit/carry-chain vs O(1) partial-sum
    vs diffuse reduction noise), (3) input operand census mapped to physical A/B roles (exact zeros,
    `(k%16, j%16)` correlation, exponent span, magnitude).
  - Optional accelerator: run a 1-step zero/feature census hook on the golden card to rank all model
    ops by predicted trigger dose (predictive vulnerability map). Cross-check against
    `references/test_cases_lookup_guide.md`.

- **M4 · Physical Kernel & Dispatch Confirmation (`msprof`)**
  - Profile the target model window with `msprof` (or narrow-schedule `torch_npu.profiler`) and read
    `op_summary_*.csv`: physical binary name (`Op Name` suffix, e.g. `MatMulV2` vs `MatMulV3`),
    `Input Shapes/Dtypes/Formats`, `Block Dim`, `Duration (us)`, and `aic_mac/mte2` baseline.
  - Separate **static binary dispatch** (depends only on shape/dtype/format/transpose/SoC/CANN —
    build a reusable CANN-bound map in ~1 min via `scripts/model_extract/dispatch_map_sweep.py`)
    from **dynamic tiling** (per-launch blocking/core mapping).

- **M5 · Minimization Loop: Replay → Ablation → Controls → Escalation Ladder**
  1. **Exact Operand Replay**: run `scripts/model_extract/op_replay_template.py` on M2's real `.pt`
     inputs using **validated golden** (2 consecutive raw-bit-identical runs) and a **tight loop with
     device-side flag accumulation** (NO per-call D2H sync). Verify `msprof` binary & wall-time match
     M4.
  2. **One-Factor Ablation**: replace one factor at a time (real A → synthetic Gaussian; real B →
     synthetic background + real special mask; mask → sparse subset; spread across **all** tile
     windows to defeat cross-session hot-window shift; shrink geometry within the same M4 dispatch
     region). Keep only reductions where firing survives; any drop reveals a necessary law (such as
     "sparse necessary, dense zero grid suppresses").
  3. **Control Closure (all 4 required)**: healthy-card twin `0/N`; negative stimulus arm `0/N`;
     fingerprint matches M3; ≥3 independent OS processes (or bookend-gated across epochs).
  4. **Escalation Ladder** (only if Level-0 stays NULL after passing all 5 pre-NULL audits):
     - *Level 0*: isolated primitive op + synthetic trigger + tight loop (`repro_qwen3_gradw.py`)
     - *Level 1*: primitive op + concurrent background stress (SDMA / heavy matmul / L2-HBM GEMM /
       iterative input / idle-edge `t_off` relaxation)
     - *Level 2*: `nn.Module` or minimal subgraph (e.g. `silu_backward` + MLP matmuls + background
       stress)
     - *Level 3*: minimal fixed-seed workload detector (K runs, pairwise final weights MD5, e.g.
       `repro_qwen3_gradw_workload.py`) — also useful as a regression fallback.

- **M6 · Registration & Handoff**
  - Save standalone CLI reproducer to `repro/repro_<model>_<op>.py` (and optional Level-3 fallback),
    write raw field report to `knowledge_base/field_reports/<model>_first_scene_<YYYYMMDD>.md`
    (picked up automatically by Phase K), update `references/global_fault_patterns.md` +
    `global_history/fault_pattern_index.md`, and optionally hand off as a Phase 1.1 / `4b-seed`
    detector into Phase 1–4 (§3.2.5 amplify mode).
  - **Autopilot integration**: apply the recommend-then-gate pattern at M2b (narrow dump scope),
    M5 Step 4 (escalating levels after 5-point audit), and M6 (optional handoff to Phase 1–4).

## Phase 1: Instance Generation

### 1.1 First Round (No Prior Results)
**Design input priority:** if Phase K produced `knowledge/principles/PRINCIPLES.md`,
the first-round seed is **principle-driven**: for each active principle, build instances
via K.3 (D1 pattern × D2 operator object × D3 input spec, `references/case_templates.md`),
each `inst(...)` carrying a `# P-NNN / T-<D1>-<D2>-<D3>` rationale comment. On top of that principle-driven core, keep the
hardware-unit coverage baseline below (it guards breadth when the KB is narrow). If
Phase K was skipped (empty KB), the coverage baseline alone drives the seed.

Coverage baseline — seed instances designed to cover each hardware unit independently:

- **CUBE**: matmul family (various shapes, bf16/fp16), convolution ops
- **VECTOR**: element-wise ops (add, mul, relu, gelu), reduction ops
- **SCALAR**: scalar-tensor ops, indexing ops
- **L1/L2**: memory-intensive patterns with large tensors
- **MTE**: data movement ops (copy, transpose, reshape)

For each hardware unit, generate instances covering:
1. Single operator execution
2. Operator forward+backward (if differentiable)
3. Multi-stream: one SDMA stream + one compute stream
4. Multi-stream: 5 parallel streams with small shapes

Use `references/experiment_templates.md` for detailed config templates.
Reference MindCluster-AscendNPUBurn's `ascend_npu_burn/` test cases for existing stress patterns
that can be reused (port them to instance configs).

### 1.2 Subsequent Rounds
For every round after the first, instances come from the **dual-generator** path defined
in Phase 4.1 (4a → 4b-explorer + 4b-seed → 4c-merge): `explorer.py` provides the
evolutionary-search batch and a hand-written `seed_roundN.py` provides human-curated
targeted cases; `merge_instances.py` dedups them into one `instances.json`. See Phase 4.1
for the exact commands. Ensure all generated instances pass the HBM capacity check
(estimated memory ≤ 80% available HBM).

### 1.3 User Confirmation
Present the generated instances to the user as an **explicit per-test-case list** so the user
can review exactly what will run. A "test case" = **operator + shape + dtype (+ mode + stream count)**.
Display a table like:

```
| # | test case (operator | shape | dtype)            | mode         | streams | reps  | target HW |
|---|--------------------------------------------------|--------------|---------|-------|-----------|
| 1 | matmul | [6144,6144]+[6144,6144] | bfloat16      | single       | 1       | 600   | CUBE      |
| 2 | conv2d | [64,128,32,32]+[256,128,3,3] | bfloat16 | single       | 1       | 300   | CUBE      |
| ...                                                                              |
```

Also show:
- Count and distribution by hardware unit (CUBE/VECTOR/SCALAR/MTE/L1)
- Count and distribution by execution mode (single / fwd_bwd / chain / multi_stream)
- Highlight instances targeting the user-specified suspected units
- Total estimated executions (sum of repeat_count) and approximate wall-clock time

Ask: continue with this set, or adjust?

**ALWAYS render the per-test-case table (above) and the mode/HW distribution to the user, in BOTH
autopilot modes.** The table is mandatory visible output every round — autopilot only controls
whether Claude *waits* for confirmation, never whether the table is shown.

**Apply the recommend-then-gate pattern (see "Autopilot Mode" above).** Claude's recommendation here
is normally "run this set as-is" (with the rationale that it covers the suspected units / reuses known
detectors). Then:
- **autopilot ON**: state the recommendation in one line, **still show the table above**, log it,
  proceed to Phase 2 immediately.
- **autopilot OFF**: present the table + recommendation, then `AskUserQuestion` with options
  ["Run this set (Recommended)", "Adjust — I'll specify"], and WAIT.

### 1.4 Generator Script Placement & Deterministic IDs
A round's generator script (a hand-written `seed_roundN.py`, or `explorer.py` for evolved
rounds) is itself a session artifact — **co-locate it with the round's output**, inside the
session dir:

```
$S/round_NNN/
  seed_roundN.py            # hand-written generator for this round's targeted cases (4b-seed)
  seed_instances.json       #   → its output
  explorer_instances.json   # explorer.py output (4b-explorer); no committed script, run ad hoc
  instances.json            # merged final set (4c merge_instances.py) — what Phase 2 runs
  results.jsonl             # harness output, keyed by the same instance_ids
```

Why co-locate: the generator documents *exactly* how this round's test cases were designed, and
keeping it next to its data makes the round self-contained and reproducible. The skill's
`scripts/` dir holds only the path-agnostic infrastructure (`operator_harness.py`,
`result_analyzer.py`, `explorer.py`, `merge_instances.py`, `session_paths.py`) — never per-round
generators.

Co-located generators must be **location-independent** (they may be re-run from their session dir,
not `scripts/`). Use the bootstrap pattern already in the existing `seed_roundN.py` files: walk up
from `__file__` to the dir containing `SKILL.md` to find the skill root, then `import session_paths`.

**Deterministic `instance_id` (MANDATORY).** A generator's `instance_id` must be a stable hash of
the test case's defining fields (operators + input shapes/dtypes/distributions + mode + stream
count + operator_config), via `scripts/session_paths.py:deterministic_instance_id()`. The analyzer
joins `results.jsonl` ↔ `instances.json` by `instance_id`, and the harness copies the id straight
from the instance into each result record. A random uuid would change on every re-run and silently
break that join. Deterministic ids mean: re-running the generator reproduces the *same*
`instances.json`, so prior `results.jsonl` stay matched. **Both** generators obey this: `explorer.py`
derives ids via `deterministic_instance_id` with prefix `r{round}` and a fixed RNG seed
(`--round`), and seeds use the same call with their own `ID_PREFIX`.

## Phase 2: Execution

### 2.1 Run Harness
Execute all instances via `scripts/operator_harness.py` on the **faulty** device. Paths go under
the session dir `$S = results/<machine_id>/session_<YYYYMMDD>_<sid8>`:
```
python scripts/operator_harness.py \
  --instances $S/round_NNN/instances.json \
  --output $S/round_NNN/results.jsonl \
  --machine-id <machine_id> --device-id <faulty_device_id>
```

**Healthy-card control (REQUIRED when available).** Run the IDENTICAL instance set on a known-good
card in parallel, so non-determinism artifacts can be filtered out:
```
python scripts/operator_harness.py \
  --instances $S/round_NNN/instances.json \
  --output $S/round_NNN_control_device<good>/results.jsonl \
  --machine-id <machine_id> --device-id <good_device_id>
```
A mismatch only counts as a real fault if the faulty card mismatches **where the healthy card does not**.
This is essential — see `references/global_fault_patterns.md` "False-Positive" patterns: some configs
(e.g. ≥5 concurrent cube streams, domain-limited ops on signed input) diverge bit-exactly on EVERY card.

**Observable-metric recording (REQUIRED when instances carry `observe_metrics`).** Principle-driven
instances (Phase K) each declare the npu-smi metric(s) they are designed to move. Run the harness
with `--monitor` on BOTH faulty and control cards so every instance gets a per-instance
`load_metrics` record (`aicore`/`aivector`/`power`/`temp`/`hbm_bw` mean/max/p95, via
`npu_smi_monitor.py`). Also capture a short **idle baseline** (monitor the card ~30s at rest
before the round or reuse the first instance's pre-load samples) — Phase 3's mechanism check
(§3.2.5) compares each instance's metrics against that baseline.

**Print the executed command(s) before running, in BOTH autopilot modes.** Show the exact command line(s)
being executed (faulty card + healthy control) as fenced code blocks so the user can see — and later
reproduce — exactly what ran. Frame this generically as "the stress script and its invocation":
`operator_harness.py` is the default, but if a future round generates a custom stress script (e.g. a
bespoke reproducer instead of the generic harness), print *that* script's path and full command line
here instead. The rule is "print whatever you actually execute," not "print the harness."

### 2.2 Execution Protocol
For each instance:
1. Generate input tensor(s) according to input_configs (distribution, shape, dtype)
2. **First run**: execute operator → store result as golden value
3. **Subsequent runs** (repeat_count times): execute operator → compare with golden using `torch.any(golden != res)`
4. Log mismatch details: stream index (if multi-stream), mismatch count, first N mismatch positions

### 2.3 Execution Modes

**Single operator**: Run one operator, compare result.

**Forward+Backward**: Run forward pass, store golden. Run backward from forward output. Compare both forward and backward results.

**Chain (sequential)**: Op1 → Op2 → Op3. First run saves all intermediate outputs as golden. Subsequent runs compare all intermediates. Choose validation strategy:
- *In-stream*: validate each intermediate within the same stream (may affect timing)
- *Deferred*: store all intermediates, validate after all ops complete (requires more HBM)

**Multi-stream**: N streams running concurrently.
- At least one stream runs SDMA/data-movement while another runs compute
- Validate all streams independently
- Intermittent SDMA: the SDMA stream periodically pauses (0.5-1s) and restarts to create load transients

### 2.4 Continuous Execution
- Run instances back-to-back without gaps to maintain NPU pressure
- If an instance completes, immediately start the next one
- Monitor HBM usage; if approaching limit, pause and let deferred validations drain

## Phase 3: Analysis

### 3.1 Compute Statistics
Run `scripts/result_analyzer.py`, passing the healthy-card control and requesting a
**per-test-case report**:
```
python scripts/result_analyzer.py \
  --results $S/round_NNN/results.jsonl \
  --instances $S/round_NNN/instances.json \
  --output $S/round_NNN/summary.json \
  --history global_history/ \
  --control $S/round_NNN_control_device<good>/results.jsonl \
  --report $S/round_NNN/per_case_report.md \
  --machine-id <machine_id> --faulty-device <faulty_device_id>
```

Produces:
- **`per_case_report.md`** — one row per test case (operator + shape + dtype + mode + streams),
  with mismatch count, error rate, healthy-card control mismatch count, **device-specific**
  mismatch count (faulty − control), and a status verdict. THIS is the primary artifact to
  show the user.
- Per-instance / per-operator / per-hardware-unit / per-mode / per-dtype error rates
- Each instance row is self-describing: `operator`, `shape`, `dtype`, `case_id`,
  plus `valid` / `invalid_reason` (non-deterministic configs are auto-flagged INVALID)
- `valid_signal`: device-specific mismatches over valid runs (the trustworthy fault rate)

### 3.2 Extract Fault Patterns
Identify new patterns where error rate exceeds baseline:
- New `{operator, hw_unit, dtype, shape_family, mode}` combinations with elevated errors
- Correlations: does multi-stream consistently amplify errors for specific operators?
- Load-transient effects: do intermittent-SDMA instances show higher errors?

### 3.2.5 Two-Layer Judgment & Principle Write-Back (per round, after §3.2)

Judge the round on **two layers**, then write the outcome back to the knowledge chain.
This is what turns "no fault found" from a dead end into a steering signal.

**Layer 1 — fault fired?** (device-specific mismatch > 0 on any instance)
- YES → **amplify mode (乘胜追击)**: analyze which instance/config fired and design
  the next round to **raise the firing probability** (higher reps, denser shape grid
  around the firing config, its principle's full D1×D2×D3 family). Work toward the
  **minimal fault-firing case** — shrink shape/reps/streams while the fault still
  fires (past example: cumsum minimal case [14336,2048]). Record the firing recipe +
  minimal case into the principle's `evidence_log` and `references/global_fault_patterns.md`.

**Layer 2 — no fault → check the observable metrics** (per-instance `load_metrics`
vs the round's idle baseline, against each instance's `observe_metrics` expectation)
- **Mechanism-validated (metric moved as designed)**: e.g. a case designed to raise
  temperature did raise `temp`, though no fault fired. This is a **positive signal** —
  the mechanism chain holds on this hardware; the fault threshold just wasn't reached.
  Write back to the principle (`evidence_log`: metric level achieved, e.g.
  "temp +18°C @ 0% fault"), raise confidence slightly, and steer the next round to
  push the SAME mechanism harder (higher duty cycle, more streams, larger shapes) —
  do NOT abandon the principle.
- **Mechanism-flat (metric did not move)**: the D1/D2/D3 values failed to realize the
  physical quantity on this hardware. Record the ineffective values in the principle's
  `evidence_log`, lower confidence, and redesign the values (or deprecate the
  principle if repeated). A flat metric with no fault is the only true negative.

**User-specified faulty machine + operator mode.** When the user has named the faulty
machine and suspect operator(s), iteration is **firing-probability maximization**:
every round's steering (§4a) is judged by whether the device-specific error rate on
the target operator rose, and the goal artifacts are (a) the stable firing recipe and
(b) the **minimal firing case**, both written to the knowledge chain as conclusions.
If the fault cannot be fired stably, or design principles fail to raise the firing
probability over successive rounds, **keep iterating** — this mode adds no stop
condition beyond the standard convergence check (§3.3) / MAX_ROUNDS.

### 3.3 Check Convergence
Evaluate three conditions against the last 5 rounds (see `references/convergence_criteria.md`):

**Condition A**: The average error rate across all operators that have ever detected an error
has fluctuated less than ±10% (relative) for 5 consecutive rounds.

**Condition B**: No new operator has entered the Top-5 detection rate ranking for 5 consecutive rounds.

**Condition C**: No new fault pattern (new `operator+hw_unit+mode` combination with >0% detection rate)
has been discovered for 5 consecutive rounds.

All three conditions must be met for convergence.

**Max-rounds cap (automatic stop, both modes).** Before starting the next round, check
`round_num < MAX_ROUNDS` (`MAX_ROUNDS = 10` default; overridable via `/npu-pressure-test max_rounds=N`).
If the next round number would EXCEED the cap AND convergence is not yet reached → STOP: report
convergence status + the cap, and hand control back to the user (ask whether to raise the cap or stop).
This guarantees an unattended (autopilot ON) run cannot loop forever burning NPU time when a fault
never stabilizes. A converged stop and a max-rounds stop are both final until the user resumes. On **any** stop
(converged, max-rounds, or user-initiated), offer the coverage map report (§3.5) before handing
control back.

### 3.3.1 Dormant Documented Fault — STEERING ONLY (adds NO stop condition)

**Invariant — do not violate:** the loop stops ONLY on §3.3 convergence or the MAX_ROUNDS cap (the two
"Automatic stop conditions"). This subsection does **NOT** add a third stop. `convergence_criteria.md`
is explicit — all-0% ⇒ "do NOT converge, **widen**", i.e. keep running rounds. A dormant fault is a
*state characterization* for the dormant log, **not a termination trigger**: declaring "dormant" never
ends the run; the user ends early only via the Early-Stopping Override. (An earlier draft of this
subsection wrongly added a "confirmed-dormant stop"; that was an unauthorized third stop condition and
has been removed — the agent must not invent termination criteria to justify stopping short of
convergence / MAX_ROUNDS.)
**Applies when:** this machine already has a **DOCUMENTED real fault** (an entry tagged REAL FAULT
in `references/global_fault_patterns.md` / `global_history/operator_error_rates.json` keyed to this
`machine_id`), AND the current round(s) show **0% device-specific signal** on that fault's canonical
detector(s).

**Two defaults are WRONG here — do not follow them blindly:**
1. §3.3's edge case says "all error_rates = 0 → do NOT converge, widen the search space." Widening the
   *operator* search **cannot surface a dormant marginal resource** — the hardware is simply behaving
   this session. Blindly widening wastes NPU time.
2. `result_analyzer.py` prints `Convergence: MET` when every instance is 0% across rounds. This is a
   **false convergence** — `convergence_criteria.md` explicitly says all-0 = *do NOT converge*. Read
   `MET` on an all-0 round as "no signal observed," NOT "fault characterized."

**Dormancy-correct strategy (re-probe, do not widen).** Re-run the pattern's canonical detectors
(read its `trigger_recipe` / `best_config` from `global_fault_patterns.md`) as **≥3 INDEPENDENT
PROCESSES**: each is a fresh `operator_harness.py` invocation (new OS process → new torch init → new
device launch layout → an *independent shot*). This matters because Pattern 5's bad output column /
cumsum row band **drifts per process**, so each process is an independent trial (Pattern 6 Lesson 5:
"a single clean run NEVER exonerates an intermittent card; reproduce ≥3 independent times"). Layout:
```
$S/round_NNN/proc0/results.jsonl   # fresh process 0
$S/round_NNN/proc1/results.jsonl   # fresh process 1
$S/round_NNN/proc2/results.jsonl   # fresh process 2
$S/round_NNN/results.jsonl         # = cat proc0 proc1 proc2 (deterministic instance_ids keep the join stable)
```
Run the 3 procs **sequentially** per device (not concurrently on the same card — that interleaves
launch layouts and risks OOM, confounding "independent process"); run the faulty + control devices in
parallel. Use high repeat per proc so each clean proc is statistically decisive (cumsum-class ~5%/call
→ ≥800 reps/proc; matmul-class burst ~1.6%/call → ≥2500 reps/proc).

**Dormant under low stress ⇒ ESCALATE to a stress wake-attempt (do NOT stop).** "0% on the canonical
detectors" measured only under *single-mode / low-stress* conditions means the detectors aren't firing
*in the current stress regime* — NOT that the card is exonerated. The fault principles (Principle 2
high-stress amplification, Principle 4 multi-stream, Principle 5 load-transient current surges) say
stress RAISES trigger probability, so the correct response to dormancy is to **turn up the stress**, not
terminate. The wake-attempt round applies the stress levers the low-stress rounds omitted:
1. **Concurrent SDMA load transients + detector compute (multi_stream, 2–3 streams, NOT ≥5 cube).**
   `stream_roles` = one `sdma_copy_intermittent` (active burst → idle gap → restart; each restart is a
   current surge that couples into the compute stream — Principle 5) + one `compute`/`cube_compute`
   running the **canonical detector op itself** (e.g. cumsum bf16 dim=1, matmul bf16). Multi-stream
   inputs MUST be `uniform` (Pattern 3). The harness passes `op_kwargs` in the compute role, so
   kwarg-bound detectors (cumsum `dim=1`) run *under* the load-transient stress — this is the primary
   wake vector for a marginal memory/accumulator resource.
2. **Bigger / longer single-mode detectors** (more of the marginal resource exercised, more sustained
   heat): e.g. cumsum `[32768,*]` at repeat ≥800, matmul `[8192,8192]²` at repeat ≥3000.
Run the wake-attempt as **≥3 independent processes** (same independent-shot rationale as above).

**The loop STILL CONTINUES (no stop).** Even after a stress-escalation round returns 0% device-specific
across ≥3 independent processes, append the observation to `global_history/operator_error_rates.json`
(dormant log — a record) AND **proceed to the next round** (§4.1) until §3.3 convergence or MAX_ROUNDS.
Declaring "dormant" only characterizes the current state for the log; it does not terminate. Varying
the stress across rounds (different shapes / stream counts / dtypes / time-of-day) is how a resurface
is eventually caught, and that search is bounded by MAX_ROUNDS — never by a self-declared "dormant".
Only the `result_analyzer.py` `no_signal` flag plus the MAX_ROUNDS cap bound an all-0 run.

**If the wake-attempt FIRES** → drop out of the dormant path: treat the firing case as a `FAULT SUSPECT`,
capture mismatch positions + magnitude (pinned-tile vs random-spread), and proceed to localization
rounds (the fault has resurfaced this session).

### 3.4 Present Results to User
Display the **per-test-case result table** as the primary output (read from
`per_case_report.md` and render it to the user). Each row = one test case:

```
| # | test case (operator | shape | dtype) | mode | streams | runs | mismatch | rate | control mm | device-specific | status |
```

Status verdicts (explain the legend to the user):
- `ok` — no mismatch, deterministic
- `INVALID` — non-deterministic config (e.g. ≥5 concurrent cube streams), auto-excluded from the fault signal
- `artifact` — mismatches but the healthy control fails identically → NOT a fault
- **`FAULT SUSPECT`** — device-specific mismatch (faulty card fails, healthy control passes) → investigate this case first

Then also show:
- **Valid signal** (device-specific mismatches / valid runs) — the trustworthy headline number
- Top-5 detecting test cases (valid, device-specific), each with its operator + shape + dtype + mode
- Any new fault patterns discovered (`{operator, hw_unit, dtype, shape_family, mode}`)
- Convergence status (how many consecutive rounds stable)
- Strategy weight changes (which strategies produced the best results)

Ask: continue to next round, adjust strategy, or stop?

**ALWAYS render the per-test-case result table (above) and the valid-signal / top-detectors summary
to the user, in BOTH autopilot modes.** Like Phase 1.3, the table is mandatory visible output every
round — autopilot only controls whether Claude *waits*, never whether the results are shown.

**Apply the recommend-then-gate pattern (see "Autopilot Mode" above).** Claude's recommendation here
is data-driven: if a `FAULT SUSPECT` appeared or error rates are still changing → recommend
"continue to next round" (with the steering that amplifies the suspect); if converged (§3.3) →
recommend "stop and finalize"; if the max-rounds cap is hit → recommend "hand back to user".
Then:
- **autopilot ON**: state the recommendation in one line, log it, and execute it (continue / finalize /
  hand-back) — do NOT call AskUserQuestion.
- **autopilot OFF**: present results + recommendation, then `AskUserQuestion` with options
  ["Continue to next round (Recommended)", "Adjust strategy", "Stop"], and WAIT.

### 3.5 Coverage Map Report (offer after the run)

After the run completes — **every** run-end: a converged stop (§3.3), the `MAX_ROUNDS` cap,
or a user-initiated stop — OFFER to generate the **pressure-test capability map**, a
self-contained HTML dashboard (`scripts/coverage_map.py`) that visualizes:
- the **capability space** the tool can cover: operators, **Ascend chip components (AIC = cube /
  矩阵核, AIV = vector / 向量核, MTE = 访存引擎, Scalar)** + the **累加器 accumulator**
  sub-resource, dtype, data distribution, execution mode, stream count, sparse `zero_fraction`;
- the **coverage achieved** per dimension, plus operator×dtype and operator×distribution heatmaps
  (cell = device2 runs; ⚡ = device-specific fault);
- a top-of-page **data-driven 压测结论 (conclusion)**: the confirmed fault + top detector/condition,
  OR — if no device-specific fault was found — the next high-priority exploration directions
  (derived from the coverage gaps);
- per-round **progress** and the **device-specific fault findings** table.

**Command** (scans the machine's whole results tree; light theme; refreshable; reads
device0 control so "device-specific" = device2 hits where device0 = 0):
```
python scripts/coverage_map.py --machine <machine_id> --out coverage_map.html
# scope to one session:   --session session_YYYYMMDD_<sid8>
```
Re-running after each round **refreshes** the map in place — coverage and progress accumulate,
so it doubles as a living "how thoroughly have we probed this card" view.

**Apply the recommend-then-gate pattern.** Generating is cheap and read-only, so the
recommendation is normally "generate it":
- **autopilot ON**: state the recommendation in one line, run `coverage_map.py`, report the output
  path + the headline conclusion, then proceed — do NOT call AskUserQuestion.
- **autopilot OFF**: present the recommendation, then `AskUserQuestion` with options
  ["Generate coverage map (Recommended)", "Skip"], and WAIT.

**Reading the map.** A "device-specific fault" cell is the raw device2−device0 delta; some can be
Pattern-7 multi-stream *artifacts* (per-card probabilistic whole-tensor non-determinism) rather
than real faults. The map marks `multi_stream` hits as artifacts; single-mode hits are the
trustworthy real-fault signal — confirm any real fault with the Pattern-4 spatial discriminator
(pinned-tile ≡13mod16 + sparse + O(1) magnitude).

## Phase 4: Evolution Decision

### 4.1 If NOT Converged — explorer loop (4a → 4b)

**4a. Collect user steering input.** Before generating the next round, gather how to
steer the search. This is the primary way human knowledge enters the loop. Prompt:
```
下一轮压测希望侧重什么？可任选或组合：
- 算子倾向：例如 侧重 matmul 算子 / 多测 reduction 类
- 硬件倾向：例如 加大 VECTOR 核压力 / 集中压 CUBE
- 执行模式：例如 提高并发流数 / 增加 SDMA 负载瞬变
- 怀疑的硬件单元（若未指定过）
- 其他：更具体的 shape / dtype / 复现方向
```
Parse the answer into structured `user_guidance`, e.g.
`{"suspected_hw_units": ["VECTOR"], "focus_operators": ["matmul"], "hint": "加大 vector 核压力"}`.

**Apply the recommend-then-gate pattern (see "Autopilot Mode" above).** Claude derives a recommended
`user_guidance` from the current round's results, following §3.2.5's signal classification:
**fault-fired** → amplify the firing config (its operator family + suspected hw unit + higher
repeat / denser shape grid + minimal-case shrinking); **mechanism-validated** → push the same
principle harder (higher duty cycle / more streams / larger shapes — the metric responded, the
threshold wasn't reached); **mechanism-flat** → redesign that principle's D1/D2/D3 values or
broaden to an untested hw unit / dtype / mode. In user-specified faulty machine + operator
mode, steering is firing-probability maximization on the named operator (§3.2.5). Then:
- **autopilot ON**: write the recommended `user_guidance` to `$S/round_MMM/user_guidance.json`
  (the explorer reads it), log it in one line, and proceed to 4b — do NOT call AskUserQuestion.
- **autopilot OFF**: present the prompt + the recommendation, then `AskUserQuestion` (options:
  "Use recommended steering (Recommended)" / "I'll specify"), and WAIT; write whatever the user
  chose (the recommended guidance or their custom answer) to `user_guidance.json`.

**4b. Dual-generator (run in parallel).** The next round's instances are produced by TWO
generators; their outputs are merged in 4c. Let `M = N+1` be the next round number.

**4b-explorer · `scripts/explorer.py`** — combines the user guidance from 4a with the
current round's operator results. It uses a fixed RNG seed derived from `--round`, so a
re-run reproduces byte-identical output (and thus the same `instance_id`s):
```
python scripts/explorer.py \
  --previous-summary $S/round_NNN/summary.json \
  --operator-catalog <catalog.json> \
  --user-guidance   $S/round_MMM/user_guidance.json \
  --round M \
  --output $S/round_MMM/explorer_instances.json \
  --count <explorer_share>   # e.g. 15
```
The explorer maps the user's hints onto its 5 strategies; `focus_operators` biases
`hw_targeting` / `novel_operator` toward the requested operator family, and
`suspected_hw_units` raises those units' targeting priority.

**4b-seed · hand-written `seed_roundM.py`** — Claude writes a NEW co-located seed
generator for the cases needing deliberate human judgement (targeted reproducers, in the
spirit of round_005 which surfaced the fault via hand-picked cases). **Consult
`knowledge/principles/PRINCIPLES.md` when it exists**: re-probe confirmed principles
against the new round's evidence, and design falsification/confirmation cases for
active principles not yet exercised (K.3's three dimensions — D1 pattern × D2 operator
object × D3 input spec — apply here too). Reuse the existing
seed pattern verbatim: the SKILL.md-root bootstrap → `import session_paths`, the `inst()`
helper, and `deterministic_instance_id(ID_PREFIX="r{M}", ...)`. Co-locate it at
`$S/round_MMM/seed_roundM.py` and run it → `$S/round_MMM/seed_instances.json`. The seed
is where the round_005-style "manual case curation" lives on.

**4c. Merge** with `scripts/merge_instances.py` — dedup and concatenate both sets (seed
wins on collision), producing this round's `instances.json`:
```
python scripts/merge_instances.py \
  --seed     $S/round_MMM/seed_instances.json \
  --explorer $S/round_MMM/explorer_instances.json \
  --output   $S/round_MMM/instances.json
```
Then **return to Phase 1.3** to confirm the merged set with the user before executing.

### 4.2 If Converged
1. **Write machine summary**: `$S/machine_summary.md` (one per session, incrementally maintained)
   - Machine identity, fault description
   - **The top detecting test cases** — each as operator + shape + dtype + mode (the exact
     reproducible configuration), copied from the final round's `per_case_report.md`
   - Key fault patterns discovered
   - Convergence statistics (total rounds, total executions, peak error rate)
   - Note: the canonical summary may also be mirrored at `results/<machine_id>/machine_summary.md`
     for quick access, but the session-scoped copy is the source of truth.

2. **Update global operator error rates**: `global_history/operator_error_rates.json`
   - Merge this machine's per-operator error rates into the global dataset
   - Record machine_id, operator, best config, error rate

3. **Update fault pattern index**: `global_history/fault_pattern_index.md`
   - This is the inverted-index SUPPLEMENT to step 4's narrative — do NOT duplicate prose here,
     only add the new pattern's ID to the relevant rows of the by-hw-unit / by-operator-family /
     by-dtype / by-mode / by-reality tables (each entry points back to a Pattern ID in
     `references/global_fault_patterns.md`). See the file's own "How to Update" section.

4. **Refresh global fault patterns**: `references/global_fault_patterns.md`
   - Add newly discovered patterns with: fault description, associated hardware unit,
     high-detection operators, shape/dtype characteristics, multi-stream characteristics

5. **Append execution archive**: `global_history/execution_archive.jsonl`
   - Compressed summary: machine_id, rounds, total_executions, top_detectors

6. **Git commit** all changes with message:
   ```
   pressure-test: converge on machine <machine_id>

   Rounds: N, Total executions: M, Peak error rate: X%
   Top detector: <operator> at Y%
   New patterns: <count>
   ```

### 4.3 Post-Convergence
Present final report to user. **First, offer the coverage map report (§3.5)** — generate it
(recommend-then-gate) so the user sees a visual summary of coverage + the confirmed fault +
the top detector before deciding next steps. Then ask if they want to:
- Run additional targeted rounds (overriding convergence)
- Proceed to git push the global updates
- Archive this machine's results

## Key Design Decisions

- **Golden value = first run result**: The first execution of each instance is recorded as the reference.
  All subsequent runs compare bit-exact against this golden. A mismatch indicates a silent computation error.

- **Healthy-card control is mandatory when available**: bit-exact comparison can only detect a fault if
  the computation is deterministic. Some NPU configs are non-deterministic on EVERY card. Always run the
  identical instance set on a known-good card and treat a mismatch as a fault ONLY if the healthy card
  passes. The analyzer (`--control`) automates this device-specific delta.

- **Historical knowledge is a prior, not ground truth (do not blindly follow it)**: the global
  patterns / `negative_cases` / recorded rates were measured under one (software-stack, docker, thermal,
  time) state and are environment-dependent. A recorded `negative_case` (0%) CAN fire in a rebuilt
  docker or different session — observed directly when a long-K matmul listed as a negative case fired
  36/2000 device-specific. Use the priors as a sharp starting point, re-verify live in a new
  environment, and NEVER drop a historically-tested case from a faithful reproduction for "efficiency"
  (that is exactly how a resurfaced fault got missed). See §0.3 for the full rule.

- **Per-test-case reporting**: every round produces `per_case_report.md` — one row per
  **operator + shape + dtype + mode + streams** with mismatch counts, control comparison, device-specific
  delta, and a status verdict (`ok` / `INVALID` / `artifact` / `FAULT SUSPECT`). This is the primary
  artifact the user reviews each round.

- **All modes supported from start**: Single op, forward+backward, chain, and multi-stream modes are all
  available. The explorer adaptively selects which modes to use based on fault patterns and user guidance.

- **Git-based persistence**: All results and global history live in git. Each machine's folder is named
  by its unique identifier (SN or IP). Global updates happen only after convergence.

- **Session isolation (every conversation gets its own subtree)**: results are partitioned as
  `results/<machine_id>/session_<YYYYMMDD>_<sid8>/round_NNN/...`, where `<sid8>` comes from
  `$CLAUDE_CODE_SESSION_ID`. This keeps one conversation's instances/results/reports visually and
  physically separate from every other conversation's. Path computation is centralized in
  `scripts/session_paths.py` (`session_dir`, `round_dir`, `control_dir`, `latest_session_dir`,
  `legacy_dir`, plus `co_located_round_dir` for generators that live inside their own session dir,
  and `deterministic_instance_id` for stable ids) — generator scripts import it; the path-agnostic
  harness/analyzer/explorer just receive concrete paths via their `-i`/`-o` flags. Each round's
  generator script is co-located with its output (see §1.4). Pre-isolation historical rounds are
  kept under `session_legacy/` so nothing is lost. When loading prior history in Phase 0, prefer
  the newest real session, falling back to `session_legacy/`.

- **Claude orchestrates, Python executes**: Strategy decisions, convergence judgment, and global pattern
  reasoning are handled by Claude. Heavy computation (operator execution, statistics) is delegated to
  Python scripts.

- **Bidirectional extraction + replay-first minimization (Phase M)**: model-level SDC records feed
  standalone operator reproducers through a device-agnostic M0–M6 pipeline (`references/model_to_op_extraction.md`).
  Always prove determinism / calibrate noise floor before attributing divergence, verify narrow dump
  non-invasiveness on the faulty card itself, confirm physical kernel dispatch via `msprof`, and run
  tight-loop exact-operand replay before one-factor ablation or escalation.

## Scripts Reference

| Script | Purpose |
|--------|---------|
| `scripts/session_paths.py` | Session-aware path helpers (`session_dir`/`round_dir`/`control_dir`/`latest_session_dir`/`legacy_dir`). The ONLY place the `session_<date>_<sid8>` layout convention lives. |
| `scripts/autopilot_config.py` | Autopilot switch (attended vs unattended). `--on`/`--off`/`--status`/`--state`; persisted to `_state/autopilot.json`; `is_enabled()` is the entry point the recommend-then-gate pattern gates on. Driven by `/npu-autopilot-on`/`-off`/`-status` and `autopilot=on/off` skill args. |
| `scripts/operator_discovery.py` | Discover available torch_npu operators at runtime |
| `scripts/explorer.py` | Generate next-round instances using weighted ensemble. Deterministic ids via `--round` (prefix `r{N}` + fixed seed); honors `user_guidance.focus_operators` and `.suspected_hw_units`. Produces `explorer_instances.json` (4b-explorer). |
| `scripts/operator_harness.py` | Execute operators on NPU, compare results vs golden. `--device-id` targets a specific card. Run twice (faulty + healthy control) for artifact filtering. |
| `scripts/result_analyzer.py` | Compute statistics, extract patterns, check convergence. `--control <healthy_results.jsonl>` enables device-specific fault detection; `--report <out.md>` writes the per-test-case table; auto-flags INVALID non-deterministic configs. |
| `scripts/npu_smi_monitor.py` | Background npu-smi poller (AIC/AIV util, power, temp, HBM bw); `NpuSmiMonitor` class + `sample()`. Used by harness `--monitor`; ~1.1s/sample. |
| `scripts/merge_instances.py` | Merge `explorer_instances.json` + `seed_instances.json` into one round `instances.json`, dedup by test-case key (seed wins on collision). The 4c step of the dual-generator path. |
| `scripts/coverage_map.py` | Generate the **capability map** — a self-contained HTML dashboard of coverage + chip-component (AIC/AIV/MTE/Scalar+累加器) dimensions + device-specific fault findings + a top-of-page data-driven conclusion. Scans a machine's whole results tree (reads device0 control). Refreshable: re-run after each round. Offered at every run-end (§3.5). `--machine`/`--session`/`--out`. |
| `scripts/kb_inventory.py` | Phase K.0 inventory of `knowledge_base/`: per-doc sha256, new/changed/unchanged classification, docx→text caching into `knowledge/extracted_text/`, stale-facts flagging. Writes `knowledge/kb_inventory.json`; `--check` for a dry-run summary. |
| `scripts/model_extract/rank_device_proof.py` | Phase M0 multi-card rank↔physical-device empirical mapping self-proof (`torchrun`, tight loop, optional board SN + probe). |
| `scripts/model_extract/gen_msprobe_configs.py` | Phase M0–M2 `msprobe` config generator (Stage-1 MD5 scan + healthy self-control + Stage-2 narrow tensor dump). |
| `scripts/model_extract/compare_scan.py` | Phase M1 single-card batch `msprobe compare` across steps with noise-floor exclusion and FIRST SCENE printout. |
| `scripts/model_extract/compare_ranks.py` | Phase M1 same-data DDP cross-rank MD5 compare (auto-creates `proc0 -> rankK` symlink view). |
| `scripts/model_extract/compare_groups_tol.py` | Phase M1 cross-replica-group (sharded DDP / TP×PP) relative `Norm`/`Max` drift tolerance compare. |
| `scripts/model_extract/analyze_first_scene.py` | Phase M2/M3 device-agnostic raw-bit tensor forensic analyzer (1D–4D+, single-card/DDP, spatial `mod16`, tile blocks, bit-XOR histogram, input-operand census). |
| `scripts/model_extract/dispatch_map_sweep.py` | Phase M4 `msprof` matmul shape/layout dispatch sweep + `op_summary_*.csv` parser for CANN-bound dispatch map JSON. |
| `scripts/model_extract/op_replay_template.py` | Phase M5 exact-operand replay & one-factor synthetic ablation runner with validated golden and tight-loop device-side flag accumulation. |

## References

| File | Content |
|------|---------|
| `references/glossary.md` | Controlled vocabulary / terminology (golden, mismatch, sparse, pinned, mod, control, device-specific, FAULT SUSPECT, marginal resource, M·K·N, plus Phase M terms). Read FIRST; centrally manage terms here. |
| `references/model_to_op_extraction.md` | **Phase M full playbook**: device-agnostic M0–M6 pipeline for extracting standalone operator-level pressure cases from model training/inference SDC records (single-card, DDP, cross-group TP×PP, msprobe & fallback hooks, dispatch map, exact replay → ablation → escalation ladder, worked case studies & pitfalls). |
| `references/global_fault_patterns.md` | Accumulated fault patterns across all tested machines |
| `references/operator_hw_mapping.md` | Known operator→hardware unit relationships |
| `references/test_cases_lookup_guide.md` | Component→fault→detector lookup: per-component fault catalog (HBM/L2/L1/CUBE/VECTOR/SCALAR/MTE/bus), signature→component diagnostic key, detector design principles. Consult when designing a round for a suspected component or reading back which component failed. |
| `references/random_stimulus_design_principles.md` | Mechanism model & 7 transferable random-stimulus design rules for marginal-timing faults (maximum-entropy per-lane masks, non-monotonic dose windows, structural twin controls). |
| `references/experiment_templates.md` | Reusable pressure test scenario blueprints |
| `references/convergence_criteria.md` | Detailed stop-condition definitions and edge cases |
| `references/case_templates.md` | K.3 case-construction framework: three dimensions — D1 压测模式 (single/serial/parallel, continuous vs paced dispatch) × D2 算子对象 (native/fused/complex/custom Triton/AscendC) × D3 输入规格 (shape family, dtype, distribution) — with principle-driven value selection, filter rules, harness-support status, and the doc→fact→principle→D1×D2×D3→instance trace chain. Consult in Phase 1.1 and 4b-seed. |
| `repro/` | Validated standalone minimal reproducers (`repro_bmm.py`, `repro_cumsum.py`, `repro_qwen3_gradw.py`, `repro_qwen3_gradw_workload.py`) — canonical targets registered by Phase 3/4 and Phase M6. |
| `knowledge_base/` | User-supplied raw documents (papers / design_docs / hardware_specs / field_reports), original pdf/docx/latex formats, unfiltered. Phase K's only input (and Phase M6 write-back target for field reports). See its README. |
| `knowledge/facts/` | K.1 output: objective fact cards extracted by subagents (no case design), per-doc files + `FACT_INDEX.md`. Pipeline-generated, never hand-edited. |
| `knowledge/principles/` | K.2 output: `PRINCIPLES.md` — fact-derived case-design principles (mechanism chain → quantity to maximize → case-family hints), with confidence/status tracked against experimental evidence. |
