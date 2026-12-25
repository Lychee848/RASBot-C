#!/usr/bin/env python3
"""
Result Analyzer

Computes statistics from pressure test results, extracts fault patterns,
and checks convergence criteria.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any


def load_results(results_path: str) -> list:
    """Load results from JSONL file."""
    results = []
    with open(results_path) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def load_instances(instances_path: str) -> list:
    """Load instances from JSON file."""
    with open(instances_path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("instances", [data])
    return data


def _op_display(op_path: str) -> str:
    """Short display name for an operator path."""
    for prefix in ("torch_npu.", "torch.nn.functional.", "torch.ops.npu.", "torch."):
        if op_path.startswith(prefix):
            return op_path[len(prefix):]
    return op_path


def _instance_signature(inst: dict) -> dict:
    """Build a human-readable test-case signature: operator + shape + dtype (+ mode + streams).

    This is the 'test case' the user wants to see alongside each result, so every
    per-instance stat row is self-describing without needing to cross-reference instances.json.
    """
    ops = inst.get("operators", [])
    ics = inst.get("input_configs", [])
    op_str = "→".join(_op_display(o) for o in ops) if ops else "unknown"
    dtypes = []
    for ic in ics:
        d = ic.get("dtype", "unknown")
        if d not in dtypes:
            dtypes.append(d)
    shapes = [str(ic.get("shape", [])) for ic in ics]
    # e.g. "matmul | [4096,4096]+[4096,4096] | bfloat16"
    case_id = f"{op_str} | {'+'.join(shapes) if shapes else 'NA'} | {','.join(dtypes)}"
    return {
        "operator": op_str,
        "operators_full": ops,
        "shape": shapes[0] if len(shapes) == 1 else shapes,
        "dtype": dtypes[0] if len(dtypes) == 1 else dtypes,
        "case_id": case_id,
    }


def _is_invalid_instance(inst: dict) -> tuple:
    """Flag known non-deterministic / artifact-prone instance configs.

    Returns (is_invalid, reason). A bit-exact golden compare is only valid on
    deterministic computations; these configs diverge on EVERY card (incl. healthy)
    and must be marked INVALID so they don't pollute the real fault signal.
    """
    ops = inst.get("operators", [])
    mode = inst.get("execution_mode", "single")
    sc = inst.get("stream_count", 1)
    # High-concurrency cube (>=5 streams all doing matmul) -> algorithmic non-determinism
    if mode == "multi_stream" and sc >= 5 and any(
        any(k in o for k in ("matmul", "mm", "bmm", "addmm", "linear")) for o in ops
    ):
        return True, "non-deterministic: >=5 concurrent cube streams"
    return False, ""


def compute_instance_stats(instances: list, results: list) -> list:
    """Compute per-instance error rates with a self-describing test-case signature."""
    # Group results by instance_id
    by_instance = defaultdict(list)
    for r in results:
        by_instance[r["instance_id"]].append(r)

    # Build instance lookup
    instance_lookup = {}
    for inst in instances:
        iid = inst.get("instance_id", "unknown")
        instance_lookup[iid] = inst

    stats = []
    for iid, inst_results in by_instance.items():
        non_golden = [r for r in inst_results if not r.get("is_golden", False)]
        mismatches = [r for r in non_golden if r.get("mismatch", False)]
        errors = [r for r in non_golden if r.get("error")]

        inst = instance_lookup.get(iid, {})
        sig = _instance_signature(inst)
        invalid, invalid_reason = _is_invalid_instance(inst)
        stat = {
            "instance_id": iid,
            "operators": inst.get("operators", []),
            "operator": sig["operator"],
            "case_id": sig["case_id"],
            "shape": sig["shape"],
            "dtype": sig["dtype"],
            "execution_mode": inst.get("execution_mode", "single"),
            "stream_count": inst.get("stream_count", 1),
            "input_configs": inst.get("input_configs", []),
            "total_runs": len(non_golden),
            "mismatch_count": len(mismatches),
            "error_count": len(errors),
            "error_rate": len(mismatches) / max(len(non_golden), 1),
            "valid": not invalid and len(errors) == 0,
            "invalid_reason": invalid_reason if invalid else ("execution_error" if errors else ""),
        }
        stats.append(stat)

    return stats


def compute_operator_stats(instance_stats: list) -> dict:
    """Aggregate error rates by operator."""
    op_stats = defaultdict(lambda: {
        "total_runs": 0,
        "mismatch_count": 0,
        "instances": 0,
        "modes": set(),
        "dtypes": set(),
    })

    for stat in instance_stats:
        for op in stat["operators"]:
            s = op_stats[op]
            s["total_runs"] += stat["total_runs"]
            s["mismatch_count"] += stat["mismatch_count"]
            s["instances"] += 1
            s["modes"].add(stat["execution_mode"])
            for ic in stat["input_configs"]:
                s["dtypes"].add(ic.get("dtype", "unknown"))

    result = {}
    for op, s in op_stats.items():
        result[op] = {
            "operator": op,
            "total_runs": s["total_runs"],
            "mismatch_count": s["mismatch_count"],
            "error_rate": s["mismatch_count"] / max(s["total_runs"], 1),
            "instances_tested": s["instances"],
            "modes_tested": sorted(s["modes"]),
            "dtypes_tested": sorted(s["dtypes"]),
        }

    return result


def compute_hw_unit_stats(instance_stats: list, hw_mapping: dict = None) -> dict:
    """Aggregate error rates by hardware unit."""
    if hw_mapping is None:
        hw_mapping = {}

    unit_stats = defaultdict(lambda: {"total_runs": 0, "mismatch_count": 0, "operators": set()})

    for stat in instance_stats:
        for op in stat["operators"]:
            hw_units = hw_mapping.get(op, ["UNKNOWN"])
            for hw in hw_units:
                s = unit_stats[hw]
                s["total_runs"] += stat["total_runs"]
                s["mismatch_count"] += stat["mismatch_count"]
                s["operators"].add(op)

    result = {}
    for unit, s in unit_stats.items():
        result[unit] = {
            "hardware_unit": unit,
            "total_runs": s["total_runs"],
            "mismatch_count": s["mismatch_count"],
            "error_rate": s["mismatch_count"] / max(s["total_runs"], 1),
            "operators_tested": sorted(s["operators"]),
        }

    return result


def extract_fault_patterns(instance_stats: list, hw_mapping: dict = None) -> list:
    """Extract new fault patterns: {operator_family, hw_unit, dtype_family, mode, shape_family} with error_rate > 0."""
    if hw_mapping is None:
        hw_mapping = {}

    patterns = []
    seen = set()

    for stat in instance_stats:
        if stat["error_rate"] <= 0:
            continue

        for op in stat["operators"]:
            hw_units = hw_mapping.get(op, ["UNKNOWN"])
            for hw in hw_units:
                for ic in stat.get("input_configs", []):
                    dtype = ic.get("dtype", "unknown")
                    shape = ic.get("shape", [])
                    shape_family = classify_shape(shape)

                    pattern_key = (op, hw, dtype, stat["execution_mode"], shape_family)
                    if pattern_key in seen:
                        continue
                    seen.add(pattern_key)

                    patterns.append({
                        "operator": op,
                        "hardware_unit": hw,
                        "dtype": dtype,
                        "execution_mode": stat["execution_mode"],
                        "shape_family": shape_family,
                        "error_rate": stat["error_rate"],
                        "instance_id": stat["instance_id"],
                    })

    return patterns


def classify_shape(shape: list) -> str:
    """Classify a tensor shape into a size family."""
    if not shape:
        return "scalar"
    max_dim = max(shape)
    if max_dim < 256:
        return "tiny"
    elif max_dim < 1024:
        return "small"
    elif max_dim < 4096:
        return "medium"
    elif max_dim < 8192:
        return "large"
    else:
        return "xlarge"


def check_convergence(
    current_round: int,
    current_instance_stats: list,
    historical_summaries: list,
    criteria: dict = None,
) -> dict:
    """Check convergence against historical round data."""
    if criteria is None:
        criteria = {
            "threshold_relative": 0.10,
            "consecutive_rounds_required": 5,
            "top_n": 5,
        }

    threshold = criteria["threshold_relative"]
    required = criteria["consecutive_rounds_required"]
    top_n = criteria["top_n"]

    # Build historical data: list of (round_num, avg_error_rate, top_n_ops, patterns)
    historical = []
    for summary in historical_summaries:
        per_instance = summary.get("per_instance_stats", [])
        detecting_instances = [s for s in per_instance if s.get("error_rate", 0) > 0]
        if detecting_instances:
            avg_rate = sum(s["error_rate"] for s in detecting_instances) / len(detecting_instances)
        else:
            avg_rate = 0.0

        # Top-N operators
        op_rates = defaultdict(float)
        for s in per_instance:
            for op in s.get("operators", []):
                op_rates[op] = max(op_rates[op], s.get("error_rate", 0))
        top_ops = set(sorted(op_rates, key=op_rates.get, reverse=True)[:top_n])

        # Patterns
        patterns = set()
        for s in per_instance:
            if s.get("error_rate", 0) > 0:
                for op in s.get("operators", []):
                    mode = s.get("execution_mode", "single")
                    for ic in s.get("input_configs", []):
                        patterns.add((op, mode, ic.get("dtype", ""), classify_shape(ic.get("shape", []))))

        historical.append({
            "round": summary.get("round", 0),
            "avg_error_rate": avg_rate,
            "top_ops": top_ops,
            "patterns": patterns,
        })

    # Current round stats
    detecting = [s for s in current_instance_stats if s.get("error_rate", 0) > 0]
    if detecting:
        current_avg = sum(s["error_rate"] for s in detecting) / len(detecting)
    else:
        current_avg = 0.0

    current_top = set()
    current_patterns = set()
    op_rates = defaultdict(float)
    for s in current_instance_stats:
        for op in s.get("operators", []):
            op_rates[op] = max(op_rates[op], s.get("error_rate", 0))
        if s.get("error_rate", 0) > 0:
            mode = s.get("execution_mode", "single")
            for ic in s.get("input_configs", []):
                current_patterns.add((op, mode, ic.get("dtype", ""), classify_shape(ic.get("shape", []))))
    current_top = set(sorted(op_rates, key=op_rates.get, reverse=True)[:top_n])

    # Check conditions against all historical rounds
    cumulative_top = set()
    cumulative_patterns = set()
    for h in historical:
        cumulative_top |= h["top_ops"]
        cumulative_patterns |= h["patterns"]

    cond_a_passes = True
    for h in historical[-required + 1:]:
        if h["avg_error_rate"] > 0 and current_avg > 0:
            rel_change = abs(current_avg - h["avg_error_rate"]) / h["avg_error_rate"]
            if rel_change >= threshold:
                cond_a_passes = False
                break

    cond_b_passes = current_top.issubset(cumulative_top)
    cond_c_passes = current_patterns.issubset(cumulative_patterns)

    # Edge case (references/convergence_criteria.md Condition A): "If no operator
    # has ever detected an error (all error_rates = 0), the system does NOT
    # converge." Without this guard, all-0 rounds trivially satisfy A (the
    # `>0 and >0` relative-change test never fires) and B/C (empty sets are
    # subsets), so the analyzer wrongly reports "Convergence: MET" on a card
    # that has produced ZERO signal. That is a no-signal / dormant state, not
    # convergence — see SKILL.md §3.3.1 (Dormant Documented Fault).
    any_signal_ever = (current_avg > 0) or any(
        h["avg_error_rate"] > 0 for h in historical
    )

    all_pass = cond_a_passes and cond_b_passes and cond_c_passes and any_signal_ever

    return {
        "round": current_round,
        "convergence_met": all_pass,
        "no_signal": not any_signal_ever,
        "condition_a_stable_rate": cond_a_passes,
        "condition_b_stable_topn": cond_b_passes,
        "condition_c_no_new_patterns": cond_c_passes,
        "current_avg_error_rate": current_avg,
        "current_top_operators": sorted(current_top),
        "new_top_operators": sorted(current_top - cumulative_top),
        "new_patterns": sorted(current_patterns - cumulative_patterns),
        "current_round_count": len(historical) + 1,
    }


def _mm_by_iid(results):
    """Return {instance_id: [mismatch_count, valid_runs]} from a results list."""
    m = defaultdict(lambda: [0, 0])
    for r in results:
        iid = r["instance_id"]
        if not r.get("is_golden", False) and r.get("mismatch") is not None:
            m[iid][1] += 1
            if r.get("mismatch"):
                m[iid][0] += 1
    return m


def build_round_report(
    round_num: int,
    instance_stats: list,
    summary: dict,
    instances: list,
    control_results_path: str = None,
    machine_id: str = None,
    faulty_device: int = None,
) -> str:
    """Build a human-readable markdown report with a per-test-case result table.

    The table is the core deliverable for the user: one row per test case
    (operator + shape + dtype + mode + streams), with mismatch counts, validity,
    and — if a healthy-card control is provided — device-specific deltas so that
    real faults (device2-only mismatches) are separated from non-determinism artifacts.
    """
    lines = []
    lines.append(f"# Round {round_num} Report")
    if machine_id:
        lines.append(f"**Machine:** `{machine_id}` | **Faulty device:** {faulty_device}")
    lines.append("")
    tot_runs = summary.get("total_executions", 0)
    tot_mm = summary.get("total_errors", 0)
    lines.append(f"**Total executions:** {tot_runs} | **Raw mismatches:** {tot_mm} "
                 f"({100 * tot_mm / max(tot_runs, 1):.4f}%)")
    lines.append("")

    # Load control (healthy card) if provided
    control_mm = None
    control_total = 0
    if control_results_path and os.path.exists(control_results_path):
        control_results = load_results(control_results_path)
        control_mm = _mm_by_iid(control_results)
        control_total = sum(v[1] for v in control_mm.values())
        lines.append(f"**Healthy-card control:** `{control_results_path}` "
                     f"({control_total} control executions)")
        lines.append("")

    # Per-test-case table
    lines.append("## Per-Test-Case Results")
    lines.append("")
    header = "| # | test case (operator \\| shape \\| dtype) | mode | streams | runs | mismatch | rate"
    sep = "|---|---|---|---|---|---|---|"
    if control_mm is not None:
        header += " | control mm | device-specific | status"
        sep = "|---|---|---|---|---|---|---|---|---|---|"
    else:
        header += " | status"
        sep = "|---|---|---|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)

    # Sort: valid mismatches first (descending), then valid 0%, then invalid
    def sort_key(s):
        return (0 if s.get("valid") else 1, -s.get("error_rate", 0))

    for idx, s in enumerate(sorted(instance_stats, key=sort_key), 1):
        case = s.get("case_id", s.get("operator", "?"))
        mode = s.get("execution_mode", "single")
        sc = s.get("stream_count", 1)
        runs = s.get("total_runs", 0)
        mm = s.get("mismatch_count", 0)
        rate = 100 * mm / max(runs, 1)
        row = f"| {idx} | `{case}` | {mode} | {sc} | {runs} | {mm} | {rate:.3f}%"
        if control_mm is not None:
            c = control_mm.get(s["instance_id"], [0, 0])
            dspec = max(mm - c[0], 0)
            row += f" | {c[0]}/{c[1]} | {dspec} |"
        else:
            row += " |"
        # status
        if not s.get("valid"):
            reason = s.get("invalid_reason") or ""
            row += f" INVALID{f' ({reason})' if reason else ''} |"
        elif mm > 0 and (control_mm is None or mm - control_mm.get(s["instance_id"], [0, 0])[0] > 0):
            row += " **FAULT SUSPECT** |"
        elif mm > 0:
            row += " artifact (control also fails) |"
        else:
            row += " ok |"
        lines.append(row)

    lines.append("")
    # Legend
    lines.append("**Status legend:** `ok` = no mismatch & deterministic; "
                 "`INVALID` = non-deterministic config, excluded from signal "
                 "(see global_fault_patterns.md); "
                 "`artifact` = mismatches but healthy card fails identically (not a fault); "
                 "`FAULT SUSPECT` = device-specific mismatch (control passes) — investigate.")
    lines.append("")

    # Aggregates
    valid = [s for s in instance_stats if s.get("valid")]
    valid_runs = sum(s["total_runs"] for s in valid)
    valid_mm = sum(s["mismatch_count"] for s in valid)
    if control_mm is not None:
        valid_ctrl_mm = sum(control_mm.get(s["instance_id"], [0, 0])[0] for s in valid)
        dspec = max(valid_mm - valid_ctrl_mm, 0)
        lines.append(f"**Valid signal (device-specific vs control):** "
                     f"{dspec}/{valid_runs} = {100 * dspec / max(valid_runs, 1):.4f}%")
    else:
        lines.append(f"**Valid signal:** {valid_mm}/{valid_runs} = "
                     f"{100 * valid_mm / max(valid_runs, 1):.4f}% "
                     f"(run with --control to separate real faults from artifacts)")
    lines.append("")

    # Top detecting operators (valid only)
    valid_detecting = [s for s in valid if s["mismatch_count"] > 0]
    if valid_detecting:
        lines.append("## Top Detecting Test Cases (valid, device-specific)")
        lines.append("")
        for s in sorted(valid_detecting, key=lambda x: -x["error_rate"])[:10]:
            dspec = ""
            if control_mm is not None:
                dspec = f" (control: {control_mm.get(s['instance_id'], [0,0])[0]})"
            lines.append(f"- **{s['error_rate']*100:.2f}%** — `{s['case_id']}` "
                         f"[{s['execution_mode']}, {s['stream_count']}流]{dspec}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze pressure test results")
    parser.add_argument("--results", "-r", required=True,
                        help="Path to results.jsonl")
    parser.add_argument("--instances", "-i", required=True,
                        help="Path to instances.json")
    parser.add_argument("--output", "-o", required=True,
                        help="Path to summary.json output")
    parser.add_argument("--history", default=None,
                        help="Path to global_history/ directory for historical data")
    parser.add_argument("--hw-mapping", default=None,
                        help="Path to operator-to-HW mapping JSON")
    parser.add_argument("--control", default=None,
                        help="Path to a HEALTHY-card control results.jsonl (same instance set). "
                             "Enables per-test-case device-specific fault detection.")
    parser.add_argument("--report", default=None,
                        help="Path to write a human-readable per-test-case markdown report.")
    parser.add_argument("--machine-id", default=None, help="Machine id for the report header.")
    parser.add_argument("--faulty-device", default=None, help="Faulty device id for the report header.")
    args = parser.parse_args()

    results = load_results(args.results)
    instances = load_instances(args.instances)

    # Load HW mapping
    hw_mapping = {}
    if args.hw_mapping and os.path.exists(args.hw_mapping):
        with open(args.hw_mapping) as f:
            hw_mapping = json.load(f)

    # Compute statistics
    instance_stats = compute_instance_stats(instances, results)
    operator_stats = compute_operator_stats(instance_stats)
    hw_unit_stats = compute_hw_unit_stats(instance_stats, hw_mapping)
    fault_patterns = extract_fault_patterns(instance_stats, hw_mapping)

    # If a healthy-card control is provided, attach control mismatch counts + device-specific rate
    control_stats = None
    if args.control and os.path.exists(args.control):
        control_results = load_results(args.control)
        control_mm = _mm_by_iid(control_results)
        for s in instance_stats:
            c = control_mm.get(s["instance_id"], [0, 0])
            s["control_mismatch_count"] = c[0]
            s["control_total_runs"] = c[1]
            s["device_specific_mismatch_count"] = max(s["mismatch_count"] - c[0], 0)
            s["device_specific_error_rate"] = s["device_specific_mismatch_count"] / max(s["total_runs"], 1)
        control_stats = {
            "control_results": args.control,
            "control_total_executions": sum(v[1] for v in control_mm.values()),
        }

    # Load historical summaries for convergence check
    historical_summaries = []
    round_num = 1
    if args.history and os.path.isdir(args.history):
        # Try to find historical summaries from results directory
        results_dir = os.path.dirname(os.path.dirname(args.instances))
        if results_dir:
            # Walk parent directory to find other round directories
            parent = os.path.dirname(os.path.dirname(args.instances))
            if parent and os.path.isdir(parent):
                for entry in sorted(os.listdir(parent)):
                    round_dir = os.path.join(parent, entry)
                    summary_file = os.path.join(round_dir, "summary.json")
                    if os.path.isfile(summary_file):
                        try:
                            with open(summary_file) as f:
                                historical_summaries.append(json.load(f))
                        except (json.JSONDecodeError, IOError):
                            pass

    # Determine round number
    round_num = len(historical_summaries) + 1

    # Check convergence
    convergence = check_convergence(round_num, instance_stats, historical_summaries)

    # Build summary
    summary = {
        "round": round_num,
        "total_instances": len(instances),
        "total_executions": sum(s["total_runs"] for s in instance_stats),
        "total_errors": sum(s["mismatch_count"] for s in instance_stats),
        "per_instance_stats": instance_stats,
        "per_operator_stats": operator_stats,
        "per_hw_unit_stats": hw_unit_stats,
        "fault_patterns": fault_patterns,
        "new_patterns_found": [
            f"{p['operator']}+{p['hardware_unit']}+{p['dtype']}+{p['shape_family']}+{p['execution_mode']}"
            for p in fault_patterns
        ],
        "convergence": convergence,
    }
    if control_stats:
        summary["control"] = control_stats
        valid = [s for s in instance_stats if s.get("valid")]
        summary["valid_signal"] = {
            "valid_runs": sum(s["total_runs"] for s in valid),
            "device_specific_mismatches": sum(s.get("device_specific_mismatch_count", 0) for s in valid),
        }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Summary written to {args.output}")
    print(f"  Round {round_num}: {summary['total_executions']} runs, "
          f"{summary['total_errors']} errors "
          f"({summary['total_errors'] / max(summary['total_executions'], 1) * 100:.4f}%)")
    if control_stats:
        vs = summary["valid_signal"]
        print(f"  Valid device-specific signal: {vs['device_specific_mismatches']}/{vs['valid_runs']} "
              f"({100 * vs['device_specific_mismatches'] / max(vs['valid_runs'], 1):.4f}%)")
    if convergence.get("no_signal"):
        print("  Convergence: NOT MET — NO SIGNAL (all error_rates = 0 across every round; "
              "dormant / no-signal state, NOT convergence — see SKILL.md §3.3.1)")
    else:
        print(f"  Convergence: {'MET' if convergence['convergence_met'] else 'NOT MET'}")

    # Optional human-readable per-test-case report
    if args.report:
        report_md = build_round_report(
            round_num, instance_stats, summary, instances,
            control_results_path=args.control,
            machine_id=args.machine_id,
            faulty_device=args.faulty_device,
        )
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w") as f:
            f.write(report_md)
        print(f"  Per-test-case report written to {args.report}")

    if not convergence["convergence_met"]:
        flags = []
        if not convergence["condition_a_stable_rate"]:
            flags.append("rate unstable")
        if not convergence["condition_b_stable_topn"]:
            flags.append(f"new top operators: {convergence['new_top_operators']}")
        if not convergence["condition_c_no_new_patterns"]:
            flags.append(f"new patterns: {len(convergence['new_patterns'])}")
        print(f"  Issues: {', '.join(flags)}")


if __name__ == "__main__":
    main()
