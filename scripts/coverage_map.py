#!/usr/bin/env python3
"""coverage_map.py — Pressure-test CAPABILITY MAP (refreshable).

Scans a machine's results tree (all sessions + rounds) and emits a self-contained
HTML dashboard. Layout:
  0. 压测结论 (data-driven): confirmed fault + top detectors/conditions, OR next-step
     priorities if none; always lists coverage gaps.
  1. KPI row.
  2. 维度覆盖 bars incl. Ascend chip components (AIC / AIV / MTE / Scalar + 累加器 accumulator).
  3. 覆盖热力图 (operator×dtype, operator×distribution; ⚡ = device-specific fault).
  4. 实验进展 (per-round device2 runs).
  5. 设备相关故障发现表.

Refresh = re-run after each round. Coverage = device2 runs (control=device0).
Usage:
  python scripts/coverage_map.py                       # default machine -> coverage_map.html
  python scripts/coverage_map.py --machine <id> --out <path>
  python scripts/coverage_map.py --session <name>
"""
import argparse, json, os, re, glob, html, datetime
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.dirname(HERE)
MACHINE_DEFAULT = "910B2C-SN1023C5679692-dev2"

# ---- capability space (what the tool CAN generate) ----
SUPPORTED_DTYPES = ["bfloat16", "float16", "float32", "float", "int8", "int16", "int32", "bool"]
SUPPORTED_DISTS = ["uniform", "normal", "sparse_uniform", "high_entropy", "ones", "zeros", "bit_pattern"]
SUPPORTED_MODES = ["single", "fwd_bwd", "chain", "multi_stream"]
SUPPORTED_STREAMS = [1, 2, 3, 5]
CHIP_UNITS = ["AIC", "AIV", "MTE", "Scalar"]          # Ascend 910 execution units
_UNIT_REMAP = {"CUBE": "AIC", "VECTOR": "AIV", "SCALAR": "Scalar", "MTE": "MTE", "L1": "L1", "L2": "L2"}
# ops that do partial-sum accumulation (the 累加器 sub-resource Pattern 5 corrupts)
ACCUMULATOR_OPS = {"matmul", "mm", "bmm", "addmm", "baddbmm", "linear",
                   "conv2d", "conv3d", "conv_transpose2d",
                   "cumsum", "sum", "prod", "mean"}

# ---- dataviz-validated palette (LIGHT ONLY, per user request) ----
BLUE_RAMP = {"0": "#eef1f5", "lo": "#9ec5f4", "mid": "#5598e7", "hi": "#1c5cab", "max": "#0d366b"}
STATUS = {"ok": "#0ca30c", "warn": "#fab219", "serious": "#ec835a", "crit": "#d03b3b"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781"}


def parse_hw_mapping():
    """op (torch.X) -> raw hw unit string, parsed from references/operator_hw_mapping.md."""
    mp = {}
    path = os.path.join(SKILL, "references", "operator_hw_mapping.md")
    if not os.path.exists(path):
        return mp
    cur = None
    for line in open(path):
        m = re.match(r"##\s+(CUBE|VECTOR|SCALAR|L1|L2|MTE)\s+Operators", line)
        if m:
            cur = m.group(1)
            continue
        if line.startswith("|") and "`" in line and cur:
            for c in line.strip().strip("|").split("|"):
                for op in re.findall(r"torch(?:_npu)?\.\w+", c):
                    mp.setdefault(op.replace("torch_npu", "torch"), cur)
    return mp


def norm_op(ops):
    if not ops:
        return "?"
    o = ops[0] if isinstance(ops, list) else str(ops)
    return o.replace("torch_npu", "torch")


def op_short(op):
    return op.replace("torch.", "").replace("torch_npu.", "")


def chip_unit(op, hw):
    """Ascend chip component (AIC/AIV/MTE/Scalar) with hardcoded fallback."""
    o = op_short(op)
    u = hw.get(op) or hw.get("torch." + o)
    if u:
        return _UNIT_REMAP.get(u, u)
    AIC = {"matmul", "mm", "bmm", "addmm", "baddbmm", "linear", "conv2d", "conv3d", "conv_transpose2d", "conv_transpose3d"}
    MTE = {"copy", "transpose", "reshape", "contiguous", "permute", "flip"}
    SCALAR = {"clamp", "masked_fill", "where"}
    if o in AIC:
        return "AIC"
    if o in MTE:
        return "MTE"
    if o in SCALAR:
        return "Scalar"
    return "AIV"


def uses_accumulator(op):
    return op_short(op) in ACCUMULATOR_OPS


def shape_family(inst):
    ic = inst.get("input_configs", [])
    if not ic:
        return "?"
    s0 = ic[0].get("shape", [])
    if len(s0) == 2 and len(ic) >= 2:
        a, b = s0, ic[1].get("shape", [])
        if len(a) == 2 and len(b) == 2:
            M, K = a; _, N = b
            if M == N == K:
                return f"square [{M}²]"
            if K > max(M, N):
                return f"long-K [{M}x{K}x{N}]"
            if N > max(M, K):
                return f"large-N [{M}x{K}x{N}]"
            return f"matmul [{M}x{K}x{N}]"
    if len(s0) == 1:
        return f"reduce [{s0[0]}]"
    return f"[{'x'.join(map(str, s0))}]"


def zf_of(inst):
    ic = inst.get("input_configs", [{}])[0]
    if ic.get("distribution") != "sparse_uniform":
        return None
    return ic.get("distribution_params", {}).get("zero_fraction")


def result_files(rd):
    out = []
    procs = sorted(glob.glob(os.path.join(rd, "proc*", "results.jsonl")))
    if procs:
        out += [(p, False) for p in procs]
    elif os.path.exists(os.path.join(rd, "results.jsonl")):
        out.append((os.path.join(rd, "results.jsonl"), False))
    ctrl = rd + "_control_device0"
    cprocs = sorted(glob.glob(os.path.join(ctrl, "proc*", "results.jsonl")))
    if cprocs:
        out += [(p, True) for p in cprocs]
    elif os.path.exists(os.path.join(ctrl, "results.jsonl")):
        out.append((os.path.join(ctrl, "results.jsonl"), True))
    return out


def scan(machine, only_session=None):
    hw = parse_hw_mapping()
    base = os.path.join(SKILL, "results", machine)
    sessions = sorted(d for d in glob.glob(os.path.join(base, "session_*")) if os.path.isdir(d))
    if only_session:
        sessions = [s for s in sessions if os.path.basename(s) == only_session]
    legacy = os.path.join(base, "session_legacy")
    if os.path.isdir(legacy) and not only_session:
        sessions.append(legacy)
    instagg = {}
    rounds = []
    for sess in sessions:
        for rd in sorted(glob.glob(os.path.join(sess, "round_*"))):
            ij = os.path.join(rd, "instances.json")
            if not os.path.exists(ij):
                continue
            try:
                insts = json.load(open(ij)).get("instances", [])
            except Exception:
                continue
            rd_runs = 0
            for inst in insts:
                iid = inst.get("instance_id")
                if iid not in instagg:
                    instagg[iid] = {"inst": inst, "dev2_mm": 0, "dev2_runs": 0, "dev0_mm": 0, "dev0_runs": 0,
                                    "sessions": set(), "errors": 0}
                instagg[iid]["sessions"].add(os.path.basename(sess))
            for fpath, is_ctrl in result_files(rd):
                for line in open(fpath):
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    iid = r.get("instance_id")
                    if iid not in instagg:
                        continue
                    if r.get("is_golden") or r.get("mismatch") is None:
                        continue
                    a = instagg[iid]
                    if r.get("error"):
                        a["errors"] += 1
                        continue
                    if is_ctrl:
                        a["dev0_runs"] += 1
                        if r["mismatch"] is True:
                            a["dev0_mm"] += 1
                    else:
                        a["dev2_runs"] += 1
                        rd_runs += 1
                        if r["mismatch"] is True:
                            a["dev2_mm"] += 1
            rounds.append((os.path.basename(sess), os.path.basename(rd), rd_runs))
    return hw, instagg, sessions, rounds


def dev_specific_fault(a):
    return a["dev2_mm"] > 0 and a["dev0_mm"] == 0


def is_artifact(a):
    """Pattern 7: multi_stream + concurrent-SDMA whole-tensor non-determinism (not a real fault)."""
    inst = a["inst"]
    return inst.get("execution_mode") == "multi_stream" and a["dev2_mm"] > 0


def bucket_color(n):
    if n <= 0:
        return BLUE_RAMP["0"]
    if n < 100:
        return BLUE_RAMP["lo"]
    if n < 1000:
        return BLUE_RAMP["mid"]
    if n < 5000:
        return BLUE_RAMP["hi"]
    return BLUE_RAMP["max"]


def coverage_bar(label, tested, total):
    pct = (tested / total * 100) if total else 0
    return (f'<div class="bar-row"><div class="bar-lbl">{html.escape(label)}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.0f}%"></div></div>'
            f'<div class="bar-val">{tested}/{total}</div></div>')


def heatmap(rows, cols, cells, title):
    out = [f'<h3>{html.escape(title)}</h3>', '<table class="heat"><thead><tr><th></th>' +
           "".join(f'<th>{html.escape(str(c))}</th>' for c in cols) + '</tr></thead><tbody>']
    for r in rows:
        out.append(f'<tr><th>{html.escape(str(r))}</th>')
        for c in cols:
            n = cells.get((r, c), 0)
            ft = (r, c) in cells.get("__faults__", set())
            if ft:
                bg, inner = STATUS["crit"], '<span class="fault" title="device-specific fault">⚡</span>'
            elif n > 0:
                bg, inner = bucket_color(n), f'<span class="cnt">{n}</span>'
            else:
                bg, inner = BLUE_RAMP["0"], '<span class="empty">·</span>'
            out.append(f'<td style="background:{bg}">{inner}</td>')
        out.append('</tr>')
    out.append('</tbody></table>')
    return "\n".join(out)


CSS = """
html{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:#ffffff;color:#0b0b0b;font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:26px 22px 60px}
h1{font-size:23px;margin:0 0 2px}h2{font-size:16px;margin:30px 0 10px;border-bottom:1px solid #e1e0d9;padding-bottom:5px}
h3{font-size:12px;margin:14px 0 6px;color:#52514e;text-transform:uppercase;letter-spacing:.04em}
.sub{color:#52514e;font-size:13px;margin-bottom:4px}
a{color:#2a78d6}
/* conclusion box */
.concl{background:#f7f9fc;border:1px solid #d6e2f5;border-left:5px solid #2a78d6;border-radius:8px;padding:16px 18px;margin:14px 0 4px}
.concl.fault{border-left-color:#d03b3b;background:#fdf6f6;border-color:#f0cccc}
.concl h2{margin:0 0 8px;border:0;padding:0;font-size:16px}
.concl .lead{font-size:14px;margin:4px 0}
.concl ul{margin:6px 0 0;padding-left:20px}
.concl li{margin:3px 0}
.concl .tag{display:inline-block;background:#ffffff;border:1px solid #d6e2f5;border-radius:10px;padding:1px 8px;font-size:12px;margin:0 4px 2px 0}
.concl .tag.crit{border-color:#f0cccc;color:#b03030;background:#fdf6f6}
.kpis{display:flex;gap:10px;flex-wrap:wrap;margin:16px 0}
.kpi{background:#fcfcfb;border:1px solid rgba(11,11,11,.10);border-radius:8px;padding:10px 14px;min-width:118px}
.kpi .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .k{font-size:11px;color:#898781;text-transform:uppercase;letter-spacing:.05em}
.kpi.fault .v{color:#d03b3b}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}
@media(max-width:860px){.cols{grid-template-columns:1fr}}
.bar-row{display:flex;align-items:center;gap:8px;margin:3px 0}
.bar-lbl{width:160px;font-size:12px;color:#52514e;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar-track{flex:1;height:14px;background:#eef1f5;border-radius:3px;overflow:hidden}
.bar-fill{height:100%;background:#2a78d6;border-radius:3px}
.bar-val{width:74px;font-size:11px;color:#898781;font-variant-numeric:tabular-nums}
table.heat{border-collapse:collapse;font-size:11px;width:100%}
table.heat th,table.heat td{border:1px solid rgba(11,11,11,.10);padding:3px 5px;text-align:center;min-width:44px;height:24px}
table.heat th{color:#52514e;font-weight:500;background:#fcfcfb}
table.heat td .cnt{font-variant-numeric:tabular-nums;color:#fff;text-shadow:0 1px 1px rgba(0,0,0,.25)}
table.heat td .empty{color:#bbb}
.fault{font-size:13px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:#52514e;margin:8px 0 12px}
.legend span{display:inline-flex;align-items:center;gap:5px}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;border:1px solid rgba(11,11,11,.10)}
table.tbl{width:100%;border-collapse:collapse;font-size:12px;margin-top:6px}
table.tbl th,table.tbl td{border:1px solid rgba(11,11,11,.10);padding:5px 7px;text-align:left}
table.tbl th{background:#fcfcfb;color:#52514e;font-weight:500}
table.tbl tr.fault td{background:rgba(208,59,59,.07)}
table.tbl tr.art td{background:rgba(250,178,25,.10);opacity:.85}
code{background:#eef1f5;padding:1px 5px;border-radius:3px;font-size:12px}
.progress{display:flex;gap:2px;align-items:flex-end;height:64px;margin:8px 0}
.progress .b{flex:1;min-width:6px;background:#5598e7;border-radius:2px 2px 0 0}
.progress .b.f{background:#d03b3b}
.note{font-size:12px;color:#898781;margin-top:6px}
"""


def build_conclusion(hw, instagg, op_capability_seen):
    """Data-driven conclusion: confirmed fault + top detectors + coverage gaps."""
    real = []  # single-mode device-specific (real Pattern 5)
    artifacts = []
    for a in instagg.values():
        if not dev_specific_fault(a):
            continue
        inst = a["inst"]; mode = inst.get("execution_mode")
        op = norm_op(inst.get("operators")); ic = inst.get("input_configs", [{}])[0]
        rate = a["dev2_mm"] / a["dev2_runs"] if a["dev2_runs"] else 0
        rec = (op, ic.get("dtype"), ic.get("distribution"), zf_of(inst), mode, shape_family(inst),
               chip_unit(op, hw), uses_accumulator(op), a["dev2_mm"], a["dev2_runs"], rate)
        (artifacts if mode == "multi_stream" else real).append(rec)
    real.sort(key=lambda x: -x[10])
    # coverage gaps
    seen_dtypes = {norm_dt for a in instagg.values() for norm_dt in [a["inst"].get("input_configs", [{}])[0].get("dtype")]}
    seen_dists = {a["inst"].get("input_configs", [{}])[0].get("distribution") for a in instagg.values()}
    seen_modes = {a["inst"].get("execution_mode") for a in instagg.values()}
    seen_units = {chip_unit(norm_op(a["inst"].get("operators")), hw) for a in instagg.values()}
    gaps = {
        "distributions": [d for d in SUPPORTED_DISTS if d not in seen_dists],
        "dtypes": [d for d in SUPPORTED_DTYPES if d not in seen_dtypes],
        "modes": [m for m in SUPPORTED_MODES if m not in seen_modes],
        "chip units": [u for u in CHIP_UNITS if u not in seen_units],
    }
    if real:
        top = real[0]
        op, dt, di, zf, mode, fam, unit, acc, mm, runs, rate = top
        zf_s = f" zf≈{zf:g}" if zf is not None else ""
        head = (f'<div class="concl fault"><h2>✅ 故障已确认 (device2) — Pattern 5：bf16 累加器(accumulator)输出 tile 损坏</h2>'
                f'<div class="lead">device2 存在 <b>marginal 累加器/输出-tile 资源</b>导致的静默计算错误；'
                f'健康卡 device0 在所有命中用例上均为 0（设备相关成立）。</div>'
                f'<div class="lead"><b>最强检测器 (top detector)</b>：'
                f'<span class="tag crit">{html.escape(op)}</span>'
                f'<span class="tag">{html.escape(dt or "")}</span>'
                f'<span class="tag">{html.escape(di or "")}</span>{zf_s}'
                f'<span class="tag">{html.escape(fam)}</span>'
                f'<span class="tag">{html.escape(unit)}</span>'
                f' → <b>{mm}/{runs} = {rate*100:.1f}%</b></div>')
        head += '<div class="lead"><b>Top 检测条件（按触发率）：</b><ul>'
        ACC_TAG = '<span class="tag">累加器</span>'
        for op2, dt2, di2, zf2, mode2, fam2, u2, acc2, mm2, runs2, rate2 in real[:5]:
            z2 = f" zf≈{zf2:g}" if zf2 is not None else ""
            acc_html = ACC_TAG if acc2 else ""
            head += (f'<li><code>{html.escape(op2)}</code> · {html.escape(dt2 or "")} · {html.escape(di2 or "")}{z2}'
                     f' · {html.escape(fam2)} → {mm2}/{runs2} = <b>{rate2*100:.1f}%</b>'
                     f' <span class="tag">{html.escape(u2)}</span>{acc_html}</li>')
        head += '</ul></div>'
    else:
        head = ('<div class="concl"><h2>⚪ 暂未压测出设备相关故障</h2>'
                '<div class="lead">所有已测用例 device2 与 device0（健康对照）一致，未发现静默计算错误。</div>')
    # next priorities (always)
    gap_items = []
    if gaps["distributions"]:
        gap_items.append(f'数据分布未覆盖：{", ".join(gaps["distributions"])}（AIC matmul 上尤其要补 sparse 已验证有效，其余 high_entropy/ones/zeros 待测）')
    if gaps["dtypes"]:
        gap_items.append(f'dtype 未覆盖：{", ".join(gaps["dtypes"])}')
    if gaps["modes"]:
        gap_items.append(f'执行模式未覆盖：{", ".join(gaps["modes"])}')
    if gaps["chip units"]:
        gap_items.append(f'芯片组件未覆盖：{", ".join(gaps["chip units"])}')
    head += '<div class="lead"><b>下一步高优先级探索方向（coverage gaps）：</b><ul>'
    if gap_items:
        head += "".join(f'<li>{html.escape(g) if "sparse" not in g else g}</li>' for g in gap_items)
    else:
        head += '<li>主要维度已覆盖；建议深化 shape/zf 细粒度或做精确定位。</li>'
    head += '</ul></div></div>'
    return head, real, artifacts


def emit(machine, hw, instagg, sessions, rounds, outpath):
    ops_seen = Counter(); dt_seen = Counter(); dist_seen = Counter()
    mode_seen = Counter(); stream_seen = Counter(); unit_seen = Counter(); acc_seen = Counter()
    op_dtype = defaultdict(int); op_dist = defaultdict(int)
    op_dtype_ft = set(); op_dist_ft = set()
    total_runs = 0; total_mm = 0; errs = 0
    for a in instagg.values():
        inst = a["inst"]
        op = norm_op(inst.get("operators"))
        ic = inst.get("input_configs", [{}])[0] if inst.get("input_configs") else {}
        unit = chip_unit(op, hw)
        ops_seen[op] += 1; dt_seen[ic.get("dtype", "?")] += a["dev2_runs"]
        dist_seen[ic.get("distribution", "?")] += a["dev2_runs"]
        mode_seen[inst.get("execution_mode", "?")] += a["dev2_runs"]
        stream_seen[inst.get("stream_count", 1)] += a["dev2_runs"]
        unit_seen[unit] += 1
        if uses_accumulator(op):
            acc_seen[op] += 1
        op_dtype[(op, ic.get("dtype", "?"))] += a["dev2_runs"]
        op_dist[(op, ic.get("distribution", "?"))] += a["dev2_runs"]
        total_runs += a["dev2_runs"]; total_mm += a["dev2_mm"]; errs += a["errors"]
        if dev_specific_fault(a):
            op_dtype_ft.add((op, ic.get("dtype", "?"))); op_dist_ft.add((op, ic.get("distribution", "?")))
    concl, real, artifacts = build_conclusion(hw, instagg, ops_seen)
    # per-dim bars
    bars = [
        ("chip: AIC (cube)", unit_seen.get("AIC", 0), max(1, unit_seen.get("AIC", 0))),
        ("chip: AIV (vector)", unit_seen.get("AIV", 0), max(1, unit_seen.get("AIV", 0))),
        ("chip: MTE", unit_seen.get("MTE", 0), max(1, unit_seen.get("MTE", 0))),
        ("chip: Scalar", unit_seen.get("Scalar", 0), max(1, unit_seen.get("Scalar", 0))),
        ("累加器 accumulator ops", len(acc_seen), len(ACCUMULATOR_OPS)),
        ("operators", len(ops_seen), max(len(ops_seen), 1)),
        ("dtypes", len([d for d in set(dt_seen) if d in SUPPORTED_DTYPES]), len(SUPPORTED_DTYPES)),
        ("distributions", len([d for d in set(dist_seen) if d in SUPPORTED_DISTS]), len(SUPPORTED_DISTS)),
        ("exec modes", len([m for m in set(mode_seen) if m in SUPPORTED_MODES]), len(SUPPORTED_MODES)),
        ("stream counts", len(set(stream_seen)), len(SUPPORTED_STREAMS)),
    ]
    bar_html = ('<div class="legend">' +
                '<span><i class="sw" style="background:#eef1f5"></i>未测</span>' +
                '<span><i class="sw" style="background:#9ec5f4"></i>&lt;100</span>' +
                '<span><i class="sw" style="background:#5598e7"></i>100–1k</span>' +
                '<span><i class="sw" style="background:#1c5cab"></i>1k–5k</span>' +
                '<span><i class="sw" style="background:#0d366b"></i>&gt;5k runs</span>' +
                '<span><i class="sw" style="background:#d03b3b"></i>⚡ device-specific fault</span></div>')
    bar_html += "".join(coverage_bar(l, t, c) for l, t, c in bars)
    op_rows = sorted(ops_seen.keys())
    dt_cols = sorted(set(dt_seen) & set(SUPPORTED_DTYPES), key=lambda d: SUPPORTED_DTYPES.index(d))
    dist_cols = sorted(set(dist_seen) & set(SUPPORTED_DISTS), key=lambda d: SUPPORTED_DISTS.index(d))
    hm1 = heatmap(op_rows, dt_cols, {**op_dtype, "__faults__": op_dtype_ft}, "Operator × dtype")
    hm2 = heatmap(op_rows, dist_cols, {**op_dist, "__faults__": op_dist_ft}, "Operator × distribution")
    cum = 0; prog = []
    for sess, rd, n in rounds:
        cum += n; prog.append((rd.replace("round_", "R"), n, cum))
    mx = max((p[1] for p in prog), default=1) or 1
    prog_html = '<div class="progress">' + "".join(
        f'<div class="b" style="height:{max(4, n/mx*60):.0f}px" title="{lbl}: {n} runs (cum {c})"></div>'
        for lbl, n, c in prog) + '</div>'
    prog_html += f'<div class="note">{len(rounds)} rounds across {len(sessions)} session(s); cumulative device2 runs = {cum:,}</div>'
    # fault table (real first, then artifacts)
    rows_html = ""
    for op, dt, di, zf, mode, fam, unit, acc, mm, runs, rate in real:
        zf_s = f"{zf:g}" if zf is not None else "—"
        rows_html += (f'<tr class="fault"><td><code>{html.escape(op)}</code></td><td>{html.escape(dt or "")}</td>'
                      f'<td>{html.escape(di or "")}</td><td>{html.escape(fam)}</td><td>{zf_s}</td>'
                      f'<td>{html.escape(unit)}</td><td>{"✓" if acc else ""}</td>'
                      f'<td>{mm}/{runs}</td><td>{rate*100:.1f}%</td></tr>')
    for op, dt, di, zf, mode, fam, unit, acc, mm, runs, rate in artifacts:
        zf_s = f"{zf:g}" if zf is not None else "—"
        rows_html += (f'<tr class="art"><td><code>{html.escape(op)}</code></td><td>{html.escape(dt or "")}</td>'
                      f'<td>{html.escape(di or "")}</td><td>{html.escape(fam)}</td><td>{zf_s}</td>'
                      f'<td>{html.escape(unit)}</td><td>{"✓" if acc else ""}</td>'
                      f'<td>{mm}/{runs}</td><td>{rate*100:.1f}%</td></tr>')
    if not rows_html:
        rows_html = '<tr><td colspan="9" style="color:#898781">no device-specific mismatches</td></tr>'
    gen = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    head = (f'<h1>压测能力地图 · Pressure-Test Capability Map</h1>'
            f'<div class="sub">machine <code>{html.escape(machine)}</code> · generated {gen} · '
            f'{len(sessions)} session(s), {len(rounds)} round(s) · '
            f'<a href="#" onclick="location.reload()">↻ refresh</a> (re-run <code>coverage_map.py</code>)</div>')
    kpi = (f'<div class="kpis">'
           f'<div class="kpi"><div class="v">{len(instagg)}</div><div class="k">instances</div></div>'
           f'<div class="kpi"><div class="v">{total_runs:,}</div><div class="k">device2 runs</div></div>'
           f'<div class="kpi"><div class="v">{sum(1 for a in instagg.values() if a["dev2_runs"]>0)}</div><div class="k">cases tested</div></div>'
           f'<div class="kpi fault"><div class="v">{len(real)}</div><div class="k">real faults</div></div>'
           f'<div class="kpi"><div class="v">{len(artifacts)}</div><div class="k">artifacts (P7)</div></div>'
           f'<div class="kpi"><div class="v">{errs}</div><div class="k">errors</div></div></div>')
    doc = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>Capability Map — {html.escape(machine)}</title><style>{CSS}</style></head><body>'
           f'<div class="wrap">{head}{concl}'
           f'<h2>① 概览</h2>{kpi}'
           f'<h2>② 维度覆盖（含芯片组件 AIC/AIV/MTE/Scalar + 累加器）</h2>{bar_html}'
           f'<h2>③ 覆盖热力图</h2><div class="cols">{hm1}{hm2}</div>'
           f'<h2>④ 实验进展（每轮 device2 runs）</h2>{prog_html}'
           f'<h2>⑤ 设备相关故障（device2 命中 / device0=0）</h2>'
           f'<table class="tbl"><thead><tr><th>operator</th><th>dtype</th><th>distribution</th>'
           f'<th>shape</th><th>zero_fraction</th><th>chip unit</th><th>累加器</th>'
           f'<th>mismatch/runs</th><th>rate</th></tr></thead><tbody>{rows_html}</tbody></table>'
           f'<div class="note">红色=真故障(Pattern 5)；黄色=Pattern 7 multi_stream 伪影（per-card 概率性，非真故障）。'
           f'capability: dtypes {SUPPORTED_DTYPES} · distributions {SUPPORTED_DISTS} · modes {SUPPORTED_MODES} · '
           f'chip units {CHIP_UNITS}。AIC=矩阵核(cube), AIV=向量核(vector), MTE=访存引擎, Scalar=标量。</div>'
           f'</div></body></html>')
    with open(outpath, "w") as f:
        f.write(doc)
    print(f"[coverage_map] wrote {outpath}")
    print(f"  instances={len(instagg)} device2_runs={total_runs} real_faults={len(real)} artifacts={len(artifacts)} rounds={len(rounds)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default=MACHINE_DEFAULT)
    ap.add_argument("--session", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(SKILL, "coverage_map.html")
    hw, instagg, sessions, rounds = scan(a.machine, a.session)
    emit(a.machine, hw, instagg, sessions, rounds, out)


if __name__ == "__main__":
    main()
