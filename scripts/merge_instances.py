#!/usr/bin/env python3
"""
Instance Merge Tool — parallel-generator combiner.

In the dual-generator workflow (see SKILL.md Phase 4.1), the next round's
instances are produced in parallel by TWO generators:

  1. explorer.py          → explorer_instances.json  (evolutionary search)
  2. hand-written          → seed_instances.json      (human-curated, targeted)

This script merges the two into a single `instances.json` for the round,
deduplicating identical test cases. Seed instances win on collision: they are
hand-curated and represent deliberate human judgement, so they take precedence
over an explorer-generated duplicate.

A "test case" identity = (operators, execution_mode, first-input shape, dtype),
mirroring explorer.py's own dedup key and result_analyzer's per-case grouping.

Both inputs accept either {"instances": [...]} or a bare list.
"""

import argparse
import json
import os
import sys


def load_instances(path: str) -> list:
    """Load instances from a file, accepting {"instances":[...]} or bare list."""
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("instances", [])
    if isinstance(data, list):
        return data
    return []


def case_key(inst: dict) -> tuple:
    """Identity key for a test case (operators + mode + shape + dtype).

    Matches explorer.py's dedup key and the analyzer's per-case grouping, so a
    duplicate produced by both generators collapses to one row downstream.
    """
    inputs = inst.get("input_configs") or [{}]
    first = inputs[0] if inputs else {}
    return (
        tuple(inst.get("operators", [])),
        inst.get("execution_mode", ""),
        str(first.get("shape", [])),
        first.get("dtype", ""),
    )


def merge(seed_instances: list, explorer_instances: list) -> dict:
    """Merge seed + explorer, dedup with seed winning collisions.

    Seed instances are placed first (they drive the round's targeted cases);
    explorer instances are appended minus any that duplicate a seed case.
    """
    seen = set()
    merged = []

    # Seed first — curated cases take priority and reserve their keys.
    for inst in seed_instances:
        key = case_key(inst)
        if key in seen:
            continue
        seen.add(key)
        merged.append(inst)

    seed_kept = len(merged)

    # Explorer next — skip any case already covered by seed (or earlier explorer).
    explorer_dups = 0
    for inst in explorer_instances:
        key = case_key(inst)
        if key in seen:
            explorer_dups += 1
            continue
        seen.add(key)
        merged.append(inst)

    return {
        "merged": merged,
        "seed_kept": seed_kept,
        "explorer_kept": len(merged) - seed_kept,
        "explorer_duplicates_removed": explorer_dups,
        "total": len(merged),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Merge seed + explorer instance sets into one round's instances.json"
    )
    parser.add_argument("--seed", default=None,
                        help="Path to seed_instances.json (hand-written seed_roundN.py output)")
    parser.add_argument("--explorer", default=None,
                        help="Path to explorer_instances.json (explorer.py output)")
    parser.add_argument("--output", "-o", required=True,
                        help="Path to merged instances.json")
    args = parser.parse_args()

    seed_instances = load_instances(args.seed)
    explorer_instances = load_instances(args.explorer)

    if not seed_instances and not explorer_instances:
        print("Error: neither --seed nor --explorer provided any instances", file=sys.stderr)
        sys.exit(1)

    result = merge(seed_instances, explorer_instances)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"instances": result["merged"]}, f, indent=2, ensure_ascii=False)

    print(f"Merged instances written to {args.output}")
    print(f"  seed kept:                  {result['seed_kept']}")
    print(f"  explorer kept:              {result['explorer_kept']}")
    print(f"  explorer dups removed:      {result['explorer_duplicates_removed']}")
    print(f"  total:                      {result['total']}")


if __name__ == "__main__":
    main()
