#!/usr/bin/env python3
"""
Evolutionary Explorer

Generates the next round of pressure test instances using a weighted ensemble
of 5 strategies: hardware-unit targeting, genetic mutation, uncertainty-driven
exploration, fault-pattern guidance, and novel operator discovery.
"""

import argparse
import copy
import json
import os
import random
import sys
from typing import Any, Optional

# --- Bootstrap: locate skill root so we can import the path-agnostic helpers ---
# Mirrors the pattern in the co-located seed_roundN.py generators: walk up from
# this file to the dir containing SKILL.md, then import from scripts/.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SKILL_ROOT = _HERE
while _SKILL_ROOT != "/" and not os.path.exists(os.path.join(_SKILL_ROOT, "SKILL.md")):
    _SKILL_ROOT = os.path.dirname(_SKILL_ROOT)
if _SKILL_ROOT != "/":
    sys.path.insert(0, os.path.join(_SKILL_ROOT, "scripts"))
from session_paths import deterministic_instance_id  # noqa: E402

# Round-derived id prefix (set by --round; defaults to "rx" for ad-hoc runs).
ID_PREFIX = "rx"


# --- Strategy Implementations ---

def _hits_focus(op_path: str, focus_operators: list) -> bool:
    """True if `op_path` matches any focus operator hint (substring, case-insensitive).

    Lets a user steering hint like "matmul" bias selection toward matmul-family
    operators even when those operators live under several HW units. Substring
    match handles both "torch.matmul" and bare "matmul".
    """
    if not focus_operators:
        return False
    low = op_path.lower()
    return any(f and f.lower() in low for f in focus_operators)


def _weight_ops_by_focus(ops: list, focus_operators: list) -> list:
    """Return a selection pool where focus-matching operators are over-weighted.

    Focus ops are repeated (×3) so random.choice picks them more often, while
    still leaving room for the broader catalog. Pure list expansion keeps the
    selection reproducible under a fixed seed.
    """
    if not focus_operators or not ops:
        return list(ops)
    pool = []
    for op in ops:
        pool.extend([op] * (3 if _hits_focus(op, focus_operators) else 1))
    return pool

def strategy_hw_targeting(
    hw_unit: str,
    operator_catalog: dict,
    experiment_templates: list,
    count: int,
    user_guidance: dict = None,
    focus_operators: list = None,
) -> list:
    """Generate instances targeting a specific hardware unit."""
    instances = []

    # Find operators for this HW unit
    target_ops = []
    for op_path, op_info in operator_catalog.get("operators", {}).items():
        if hw_unit in op_info.get("hw_units", []):
            target_ops.append(op_path)

    if not target_ops:
        return instances

    # Over-weight focus operators in the selection pool
    selection_pool = _weight_ops_by_focus(target_ops, focus_operators or [])

    # Generate instances using templates appropriate for this HW unit
    for _ in range(count):
        op = random.choice(selection_pool)

        # Choose template based on HW unit.
        # NOTE: `five_stream_saturation` is deliberately excluded from the CUBE
        # pool — >=5 concurrent cube streams is non-deterministic on EVERY card
        # (see references/global_fault_patterns.md "False-Positive" patterns),
        # so those instances would just get flagged INVALID by the analyzer.
        # The template remains available for explicit targeting elsewhere.
        if hw_unit == "CUBE":
            template_name = random.choice([
                "multi_stream_sdma_compute",
                "multi_stream_intermittent_sdma",
                "multi_stream_3way",
            ])
        elif hw_unit == "VECTOR":
            template_name = random.choice([
                "multi_stream_sdma_compute",
                "multi_stream_3way",
                "single_op_baseline",
            ])
        elif hw_unit in ("MTE", "SCALAR"):
            template_name = random.choice([
                "single_op_baseline",
                "two_op_chain",
            ])
        else:
            template_name = random.choice([
                "single_op_baseline",
                "multi_stream_sdma_compute",
            ])

        instance = instantiate_template(
            template_name, op, experiment_templates, operator_catalog
        )
        if instance:
            # Add genetic variation to the base template
            instance = apply_genetic_mutation(instance, 0.3)  # 30% mutation probability
            # Re-stamp id deterministically after the mutation above (mutation
            # may change shape/dtype/streams, which the id must reflect).
            instance["instance_id"] = deterministic_instance_id(
                ID_PREFIX,
                instance.get("operators", []),
                instance.get("input_configs", []),
                instance.get("execution_mode", "single"),
                instance.get("stream_count", 1),
                instance.get("operator_config", {}),
            )
            instances.append(instance)

    return instances


def strategy_genetic_mutation(
    top_instances: list,
    count: int,
    mutation_rate: float = 0.5,
) -> list:
    """Mutate top-performing instances from the previous round."""
    if not top_instances:
        return []

    instances = []
    for _ in range(count):
        # Select a parent instance (weighted by error rate)
        parent = weighted_select(top_instances, key=lambda x: x.get("error_rate", 0))
        child = copy.deepcopy(parent)
        child["parent_instance_id"] = parent.get("instance_id", "unknown")
        child["source_strategy"] = "genetic_mutation"
        child = apply_genetic_mutation(child, mutation_rate)
        # Recompute a deterministic id from the MUTATED fields (operators + inputs
        # + mode + streams + config) so the same mutation reproduces the same id.
        # Drop any stale id inherited from the parent first.
        child.pop("instance_id", None)
        child["instance_id"] = deterministic_instance_id(
            ID_PREFIX,
            child.get("operators", []),
            child.get("input_configs", []),
            child.get("execution_mode", "single"),
            child.get("stream_count", 1),
            child.get("operator_config", {}),
        )
        instances.append(child)

    return instances


def strategy_uncertainty_driven(
    operator_stats: dict,
    experiment_templates: list,
    operator_catalog: dict,
    count: int,
) -> list:
    """Target operators with low sample count but potential high value."""
    # Compute uncertainty score: prioritize operators with few tests
    scored = []
    for op_path, stats in operator_stats.items():
        runs = stats.get("total_runs", 0)
        rate = stats.get("error_rate", 0)
        # High uncertainty = low run count + some error signal (or completely unknown)
        if runs < 100:
            uncertainty_score = 1.0 / max(runs, 1)
        else:
            # Low confidence interval width (using Wilson-like approximation)
            uncertainty_score = (rate * (1 - rate)) / max(runs, 1)

        scored.append((op_path, uncertainty_score))

    scored.sort(key=lambda x: x[1], reverse=True)

    instances = []
    for op_path, _ in scored[:count]:
        # Use simpler templates first for uncertain operators
        template_name = "single_op_baseline"
        instance = instantiate_template(template_name, op_path, experiment_templates, operator_catalog)
        if instance:
            instance["source_strategy"] = "uncertainty_driven"
            instances.append(instance)

    return instances


def strategy_fault_pattern_guided(
    fault_patterns: list,
    operator_catalog: dict,
    experiment_templates: list,
    count: int,
) -> list:
    """Generate instances based on historical fault patterns."""
    if not fault_patterns:
        return []

    instances = []
    for _ in range(count):
        pattern = random.choice(fault_patterns)
        op = pattern.get("operator", "")
        mode = pattern.get("execution_mode", "single")
        dtype = pattern.get("dtype", "bfloat16")
        hw = pattern.get("hardware_unit", "UNKNOWN")

        # Map the analyzer's execution_mode to a concrete template (the mode is
        # NOT itself a template name).
        instance = instantiate_template(
            _mode_to_template(mode),
            op,
            experiment_templates,
            operator_catalog,
        )
        if instance:
            # Apply pattern-specific configurations
            for ic in instance.get("input_configs", []):
                ic["dtype"] = dtype
            instance["source_strategy"] = "fault_pattern_guided"
            instance["reference_pattern"] = pattern
            instance["target_hw"] = hw
            # Re-stamp id: dtype may have just changed, so the original
            # template-derived id no longer reflects the actual test case.
            instance["instance_id"] = deterministic_instance_id(
                ID_PREFIX,
                instance.get("operators", []),
                instance.get("input_configs", []),
                instance.get("execution_mode", "single"),
                instance.get("stream_count", 1),
                instance.get("operator_config", {}),
            )
            instances.append(instance)

    return instances


def strategy_novel_operator(
    operator_catalog: dict,
    tested_operators: set,
    experiment_templates: list,
    count: int,
    user_guidance: dict = None,
    focus_operators: list = None,
) -> list:
    """Discover untested operators, prioritizing those related to suspected faulty units."""
    novel_ops = []
    priority_hw = set()
    if user_guidance:
        priority_hw = set(user_guidance.get("suspected_hw_units", []))
    focus_operators = focus_operators or []

    for op_path, op_info in operator_catalog.get("operators", {}).items():
        if op_path not in tested_operators:
            hw_units = set(op_info.get("hw_units", []))
            # Priority: focus-operator match (2) > suspected-HW match (1) > none (0)
            if _hits_focus(op_path, focus_operators):
                priority = 2
            elif priority_hw & hw_units:
                priority = 1
            else:
                priority = 0
            novel_ops.append((op_path, priority, hw_units))

    # Sort by priority (focus/suspected first), then random
    random.shuffle(novel_ops)
    novel_ops.sort(key=lambda x: x[1], reverse=True)

    instances = []
    for op_path, _, hw_units in novel_ops[:count]:
        template_name = "single_op_baseline"
        instance = instantiate_template(template_name, op_path, experiment_templates, operator_catalog)
        if instance:
            instance["source_strategy"] = "novel_operator"
            instance["hw_units"] = list(hw_units)
            instances.append(instance)

    return instances


# --- Utility Functions ---

def _mode_to_template(execution_mode: str) -> str:
    """Map an analyzer `execution_mode` value to a concrete template name.

    analyzer's summary.json uses execution_mode values like 'single' /
    'multi_stream' / 'fwd_bwd' / 'chain' — these are NOT template names. The old
    code treated the mode as a template name and silently fell back to
    single_op_baseline for everything. Map explicitly instead.
    """
    return {
        "single": "single_op_baseline",
        "fwd_bwd": "fwd_bwd",
        "chain": "two_op_chain",
        "multi_stream": "multi_stream_sdma_compute",
    }.get(execution_mode, "single_op_baseline")


def instantiate_template(
    template_name: str,
    operator_path: str,
    experiment_templates: list,
    operator_catalog: dict,
) -> Optional[dict]:
    """Create an instance from a named template."""
    templates = {
        "single_op_baseline": {
            "execution_mode": "single",
            "stream_count": 1,
            "input_configs": [{
                "shape": [4096, 4096],
                "dtype": "bfloat16",
                "distribution": "normal",
                "distribution_params": {"mean": 0.0, "std": 1.0},
            }],
            "operator_config": {},
            "repeat_count": 1000,
        },
        # Field prior (2026-07-16): LARGE + SPARSE (elements==0) matmul inputs amplify the
        # device2 marginal-unit fault ~10x and fire every process (vs dense 1/22 procs).
        # Sparse base template so the explorer can START from sparse, not only mutate to it.
        "single_op_sparse_input": {
            "execution_mode": "single",
            "stream_count": 1,
            "input_configs": [{
                "shape": [8192, 8192],
                "dtype": "bfloat16",
                "distribution": "sparse_uniform",
                "distribution_params": {"zero_fraction": 0.5},
            }],
            "operator_config": {},
            "repeat_count": 1000,
        },
        "fwd_bwd": {
            "execution_mode": "fwd_bwd",
            "stream_count": 1,
            "input_configs": [{
                "shape": [2048, 2048],
                "dtype": "bfloat16",
                "distribution": "normal",
                "distribution_params": {"mean": 0.0, "std": 0.01},
            }],
            "operator_config": {"requires_grad": True},
            "repeat_count": 500,
        },
        "two_op_chain": {
            "execution_mode": "chain",
            "stream_count": 1,
            "input_configs": [{
                "shape": [4096, 4096],
                "dtype": "bfloat16",
                "distribution": "normal",
                "distribution_params": {"mean": 0.0, "std": 1.0},
            }],
            "operator_config": {"chain_dependencies": [[0, 1]], "validation": "deferred"},
            "repeat_count": 500,
        },
        "multi_stream_sdma_compute": {
            "execution_mode": "multi_stream",
            "stream_count": 2,
            "input_configs": [{
                "shape": [4096, 4096],
                "dtype": "bfloat16",
                "distribution": "normal",
                "distribution_params": {"mean": 0.0, "std": 1.0},
            }],
            "operator_config": {
                "stream_roles": {"0": "sdma_copy", "1": "compute"},
                "sdma_config": {"copy_size_mb": 256, "intermittent": False},
            },
            "repeat_count": 500,
        },
        "multi_stream_intermittent_sdma": {
            "execution_mode": "multi_stream",
            "stream_count": 2,
            "input_configs": [{
                "shape": [4096, 4096],
                "dtype": "bfloat16",
                "distribution": "normal",
                "distribution_params": {"mean": 0.0, "std": 1.0},
            }],
            "operator_config": {
                "stream_roles": {"0": "sdma_copy_intermittent", "1": "compute_continuous"},
                "sdma_config": {"copy_size_mb": 256, "intermittent": True,
                                "active_duration_s": 0.5, "idle_duration_s": 0.8},
            },
            "repeat_count": 300,
        },
        "multi_stream_3way": {
            "execution_mode": "multi_stream",
            "stream_count": 3,
            "input_configs": [
                {
                    "shape": [2048, 2048],
                    "dtype": "bfloat16",
                    "distribution": "normal",
                    "distribution_params": {"mean": 0.0, "std": 1.0},
                },
                {
                    "shape": [8192, 8192],
                    "dtype": "float32",
                    "distribution": "uniform",
                    "distribution_params": {"low": -1.0, "high": 1.0},
                },
            ],
            "operator_config": {
                "stream_roles": {"0": "sdma_copy", "1": "cube_compute", "2": "vector_compute"},
            },
            "repeat_count": 300,
        },
        "five_stream_saturation": {
            "execution_mode": "multi_stream",
            "stream_count": 5,
            "input_configs": [{
                "shape": [512, 512],
                "dtype": "bfloat16",
                "distribution": "normal",
                "distribution_params": {"mean": 0.0, "std": 1.0},
            }],
            "operator_config": {
                "stream_roles": {"0": "compute", "1": "compute", "2": "compute", "3": "compute", "4": "compute"},
            },
            "repeat_count": 2000,
        },
    }

    template = templates.get(template_name)
    if not template:
        print(f"Warning: unknown template '{template_name}'", file=sys.stderr)
        return None

    cfg = copy.deepcopy(template)
    input_configs = cfg.get("input_configs", [])
    execution_mode = cfg.get("execution_mode", "single")
    stream_count = cfg.get("stream_count", 1)
    operator_config = cfg.get("operator_config", {})

    instance = {
        # Deterministic id: stable hash of the test case's defining fields, so a
        # re-run reproduces the SAME instances.json (the analyzer joins
        # results.jsonl <-> instances.json by instance_id; a random uuid would
        # change every run and silently break that join). See SKILL.md §1.4.
        "instance_id": deterministic_instance_id(
            ID_PREFIX, [operator_path], input_configs,
            execution_mode, stream_count, operator_config,
        ),
        "source_template": template_name,
        "operators": [operator_path],
    }
    instance.update(cfg)

    return instance


def apply_genetic_mutation(instance: dict, mutation_rate: float) -> dict:
    """Apply random genetic mutations to an instance."""
    mutated = copy.deepcopy(instance)

    # Shape mutation
    if random.random() < mutation_rate:
        for ic in mutated.get("input_configs", []):
            if random.random() < 0.5:
                shape = ic.get("shape", [4096, 4096])
                scale = random.choice([0.5, 0.25, 2.0, 4.0])
                # Apply independently per input
                for i in range(random.randint(1, len(shape))):
                    idx = random.randint(0, len(shape) - 1)
                    new_val = int(shape[idx] * scale)
                    shape[idx] = max(1, min(new_val, 16384))
                ic["shape"] = shape
                ic["mutation_applied"] = f"shape_scaled_{scale}x"

    # Dtype mutation
    if random.random() < mutation_rate:
        dtypes = ["bfloat16", "float16", "float32", "int32"]
        for ic in mutated.get("input_configs", []):
            if random.random() < 0.5:
                current = ic.get("dtype", "bfloat16")
                others = [d for d in dtypes if d != current]
                ic["dtype"] = random.choice(others)
                ic["mutation_applied"] = f"dtype_{ic['dtype']}"

    # Distribution mutation
    if random.random() < mutation_rate:
        for ic in mutated.get("input_configs", []):
            if random.random() < 0.5:
                # Field prior (2026-07-16): LARGE + SPARSE (elements==0) inputs amplify
                # the device2 marginal-unit fault — R16 sparse matmul fired ~1.2-1.3%/proc
                # (3/3 procs) vs dense ~0.1-0.3% (1/22 procs). Make sparse a FIRST-CLASS
                # mutation reachable from ANY parent distribution; the skill previously
                # sampled only dense {normal, uniform, high_entropy} and could not discover
                # this trigger on its own. zero_fraction is part of the instance_id signature
                # (session_paths.deterministic_instance_id), so variants get distinct ids.
                if random.random() < 0.35:
                    zf = random.choice([0.05, 0.1, 0.3, 0.5, 0.7, 0.9])
                    ic["distribution"] = "sparse_uniform"
                    ic["distribution_params"] = {"zero_fraction": zf}
                    ic["mutation_applied"] = f"sparse_zf{zf}"
                else:
                    dist = ic.get("distribution", "normal")
                    if dist == "normal":
                        std = ic.get("distribution_params", {}).get("std", 1.0)
                        factor = random.choice([0.1, 10.0, 100.0])
                        ic.setdefault("distribution_params", {})["std"] = std * factor
                        ic["mutation_applied"] = f"std_{factor}x"
                    else:
                        ic["distribution"] = random.choice(["normal", "uniform", "high_entropy"])
                        ic["mutation_applied"] = f"dist_{ic['distribution']}"

    # Value-level genetic mutation (bit flip probability in data generation)
    if random.random() < mutation_rate:
        if "genetic_value_mutation" not in mutated:
            mutated["genetic_value_mutation"] = {}
        bit_flip_prob = random.uniform(1e-6, 1e-3)
        mutated["genetic_value_mutation"] = {
            "bit_flip_probability": bit_flip_prob,
            "value_scale_range": [0.9, 1.1],
            "high_entropy_fraction": random.uniform(0.01, 0.1),
        }

    # Stream count mutation
    if mutated.get("execution_mode") == "multi_stream" and random.random() < mutation_rate:
        delta = random.choice([-1, 1, 2])
        current = mutated.get("stream_count", 2)
        new_count = max(2, min(8, current + delta))
        mutated["stream_count"] = new_count
        # Adjust stream roles
        roles = {}
        for i in range(new_count):
            if i == 0:
                roles[str(i)] = random.choice(["sdma_copy", "sdma_copy_intermittent"])
            else:
                roles[str(i)] = "compute"
        mutated.setdefault("operator_config", {})["stream_roles"] = roles

    # Chain length mutation
    if mutated.get("execution_mode") == "chain" and random.random() < mutation_rate:
        if len(mutated.get("operators", [])) < 4:
            # Add a random operator to the chain
            extra_op = random.choice(["torch_npu.relu", "torch_npu.mul", "torch_npu.add"])
            mutated["operators"] = mutated.get("operators", []) + [extra_op]

    mutated["mutation_rate_applied"] = mutation_rate
    return mutated


def weighted_select(items: list, key, default_weight: float = 1.0) -> Any:
    """Select an item weighted by the key function."""
    if not items:
        return None
    weights = [max(key(item), default_weight) for item in items]
    total = sum(weights)
    if total == 0:
        return random.choice(items)
    r = random.uniform(0, total)
    cumsum = 0
    for item, w in zip(items, weights):
        cumsum += w
        if r <= cumsum:
            return item
    return items[-1]


def estimate_hbm_usage(instance: dict) -> int:
    """Estimate HBM memory usage of an instance in bytes."""
    element_size = {"bfloat16": 2, "float16": 2, "float32": 4, "float64": 8,
                    "int8": 1, "int16": 2, "int32": 4, "int64": 8}
    total = 0
    for ic in instance.get("input_configs", []):
        shape = ic.get("shape", [1])
        dtype = ic.get("dtype", "bfloat16")
        size = element_size.get(dtype, 2)
        for dim in shape:
            size *= dim
        # Input + intermediate + output = roughly 3x input
        total += size * 3
    # Multiply by stream count for multi-stream
    total *= instance.get("stream_count", 1)
    return total


# --- Main ---

def generate_instances(
    previous_round_summary: dict = None,
    operator_catalog: dict = None,
    fault_patterns: list = None,
    user_guidance: dict = None,
    strategy_weights: dict = None,
    hbm_limit_bytes: int = None,
    total_count: int = 20,
    round_num: int = None,
) -> dict:
    """Generate the next round of pressure test instances."""

    # Derive round number (for the id prefix and the RNG seed) from the
    # previous summary's round field if not given explicitly. Seeding the RNG
    # makes a given (round, inputs) pair reproducible: re-running explorer with
    # the same arguments yields byte-identical instances.json, so prior
    # results.jsonl stay matched by instance_id (see SKILL.md §1.4).
    global ID_PREFIX
    if round_num is None:
        round_num = 1
        if previous_round_summary:
            round_num = int(previous_round_summary.get("round", 1)) + 1
    ID_PREFIX = f"r{round_num}"
    random.seed(1000 + round_num)

    # Default strategy weights
    if strategy_weights is None:
        strategy_weights = {
            "hw_targeting": 0.30,
            "genetic_mutation": 0.25,
            "uncertainty_driven": 0.20,
            "fault_pattern_guided": 0.15,
            "novel_operator": 0.10,
        }

    # Normalize weights
    total_weight = sum(strategy_weights.values())
    if total_weight > 0:
        strategy_weights = {k: v / total_weight for k, v in strategy_weights.items()}

    # Load templates (inline for now; can be externalized)
    experiment_templates = []

    # Determine how many instances each strategy should generate
    allocations = {}
    remaining = total_count
    for strategy, weight in sorted(strategy_weights.items(), key=lambda x: x[1], reverse=True):
        n = max(1, int(total_count * weight))
        allocations[strategy] = min(n, remaining)
        remaining -= allocations[strategy]

    if operator_catalog is None:
        operator_catalog = {"operators": {}}

    # Collect tested operators from previous round
    tested_operators = set()
    top_instances = []
    if previous_round_summary:
        for stat in previous_round_summary.get("per_instance_stats", []):
            for op in stat.get("operators", []):
                tested_operators.add(op)
            if stat.get("error_rate", 0) > 0:
                top_instances.append(stat)

    # Sort top instances by error rate
    top_instances.sort(key=lambda x: x.get("error_rate", 0), reverse=True)

    # Get operator stats
    operator_stats = {}
    if previous_round_summary:
        operator_stats = previous_round_summary.get("per_operator_stats", {})

    # Load fault patterns
    if fault_patterns is None:
        fault_patterns = []
        if previous_round_summary:
            fault_patterns = previous_round_summary.get("fault_patterns", [])

    # Determine target hardware units
    target_hw_units = ["CUBE", "VECTOR", "SCALAR", "L1", "MTE"]
    focus_operators = []
    if user_guidance:
        suspected = user_guidance.get("suspected_hw_units", [])
        # Place more instances targeting suspected units
        target_hw_units = suspected + [u for u in target_hw_units if u not in suspected]
        focus_operators = user_guidance.get("focus_operators", []) or []

    # Generate instances from each strategy
    all_instances = []
    generation_log = {}

    # 1. HW targeting
    hw_count = allocations.get("hw_targeting", 0)
    hw_instances = []
    for hw in target_hw_units:
        per_hw = max(1, hw_count // len(target_hw_units))
        hw_instances.extend(
            strategy_hw_targeting(
                hw, operator_catalog, experiment_templates, per_hw, user_guidance,
                focus_operators=focus_operators,
            )
        )
    generation_log["hw_targeting"] = len(hw_instances)
    all_instances.extend(hw_instances[:hw_count])

    # 2. Genetic mutation
    gen_count = allocations.get("genetic_mutation", 0)
    gen_instances = strategy_genetic_mutation(
        top_instances[:10], gen_count, mutation_rate=0.5
    )
    generation_log["genetic_mutation"] = len(gen_instances)
    all_instances.extend(gen_instances[:gen_count])

    # 3. Uncertainty-driven
    unc_count = allocations.get("uncertainty_driven", 0)
    unc_instances = strategy_uncertainty_driven(
        operator_stats, experiment_templates, operator_catalog, unc_count
    )
    generation_log["uncertainty_driven"] = len(unc_instances)
    all_instances.extend(unc_instances[:unc_count])

    # 4. Fault pattern guided
    fp_count = allocations.get("fault_pattern_guided", 0)
    fp_instances = strategy_fault_pattern_guided(
        fault_patterns, operator_catalog, experiment_templates, fp_count
    )
    generation_log["fault_pattern_guided"] = len(fp_instances)
    all_instances.extend(fp_instances[:fp_count])

    # 5. Novel operator
    nov_count = allocations.get("novel_operator", 0)
    nov_instances = strategy_novel_operator(
        operator_catalog, tested_operators, experiment_templates, nov_count, user_guidance,
        focus_operators=focus_operators,
    )
    generation_log["novel_operator"] = len(nov_instances)
    all_instances.extend(nov_instances[:nov_count])

    # HBM capacity check
    if hbm_limit_bytes:
        filtered = []
        for inst in all_instances:
            usage = estimate_hbm_usage(inst)
            if usage <= hbm_limit_bytes * 0.8:
                filtered.append(inst)
            else:
                # Try to reduce instance size
                for ic in inst.get("input_configs", []):
                    shape = ic.get("shape", [4096, 4096])
                    ic["shape"] = [max(1, d // 2) for d in shape]
                if estimate_hbm_usage(inst) <= hbm_limit_bytes * 0.8:
                    filtered.append(inst)
        skipped = len(all_instances) - len(filtered)
        if skipped:
            generation_log["hbm_skipped"] = skipped
        all_instances = filtered

    # Deduplicate (same operator + mode + shape + dtype)
    seen = set()
    deduped = []
    for inst in all_instances:
        key = (
            tuple(inst.get("operators", [])),
            inst.get("execution_mode", ""),
            str(inst.get("input_configs", [{}])[0].get("shape", [])),
            inst.get("input_configs", [{}])[0].get("dtype", ""),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(inst)
    generation_log["duplicates_removed"] = len(all_instances) - len(deduped)

    return {
        "instances": deduped,
        "total_generated": len(deduped),
        "strategy_weights": strategy_weights,
        "generation_log": generation_log,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate next round of pressure test instances"
    )
    parser.add_argument("--previous-summary", "-s", default=None,
                        help="Path to previous round's summary.json")
    parser.add_argument("--operator-catalog", "-c", default=None,
                        help="Path to operator catalog JSON from operator_discovery.py")
    parser.add_argument("--output", "-o", required=True,
                        help="Path to output instances.json")
    parser.add_argument("--count", "-n", type=int, default=20,
                        help="Number of instances to generate")
    parser.add_argument("--user-guidance", "-u", default=None,
                        help="Path to user guidance JSON: suspected_hw_units, "
                             "focus_operators (e.g. ['matmul']), optional hint")
    parser.add_argument("--strategy-weights", "-w", default=None,
                        help="Path to strategy weights JSON")
    parser.add_argument("--hbm-limit-gb", type=float, default=None,
                        help="HBM capacity limit in GB")
    parser.add_argument("--round", type=int, default=None,
                        help="Round number for this generation (sets the id prefix "
                             "r<N> and the RNG seed; defaults to prev round + 1)")
    args = parser.parse_args()

    # Load inputs
    previous_summary = None
    if args.previous_summary and os.path.exists(args.previous_summary):
        with open(args.previous_summary) as f:
            previous_summary = json.load(f)

    operator_catalog = {"operators": {}}
    if args.operator_catalog and os.path.exists(args.operator_catalog):
        with open(args.operator_catalog) as f:
            operator_catalog = json.load(f)

    user_guidance = None
    if args.user_guidance and os.path.exists(args.user_guidance):
        with open(args.user_guidance) as f:
            user_guidance = json.load(f)

    strategy_weights = None
    if args.strategy_weights and os.path.exists(args.strategy_weights):
        with open(args.strategy_weights) as f:
            strategy_weights = json.load(f)

    hbm_limit_bytes = None
    if args.hbm_limit_gb:
        hbm_limit_bytes = int(args.hbm_limit_gb * 1024 * 1024 * 1024)

    # Generate
    result = generate_instances(
        previous_round_summary=previous_summary,
        operator_catalog=operator_catalog,
        user_guidance=user_guidance,
        strategy_weights=strategy_weights,
        hbm_limit_bytes=hbm_limit_bytes,
        total_count=args.count,
        round_num=args.round,
    )

    # Write output
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Generated {result['total_generated']} instances")
    print(f"Strategy breakdown: {result['generation_log']}")
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
