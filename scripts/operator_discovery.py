#!/usr/bin/env python3
"""
NPU Operator Discovery

Enumerate available torch_npu operators at runtime and cross-reference with
the known operator-to-hardware-unit mapping.

Output: JSON catalog of operators with hardware unit annotations.
"""

import argparse
import json
import os
import sys
from typing import Optional


def discover_torch_npu_operators() -> dict:
    """Discover available operators from torch_npu at runtime."""
    catalog = {
        "discovery_timestamp": "",
        "torch_npu_version": "",
        "operators": {}
    }

    try:
        import torch
        import torch_npu
        from datetime import datetime, timezone

        catalog["torch_npu_version"] = torch_npu.__version__
        catalog["discovery_timestamp"] = datetime.now(timezone.utc).isoformat()

        # Enumerate torch_npu namespace for callable functions
        npu_attrs = dir(torch_npu)
        for attr_name in sorted(npu_attrs):
            if attr_name.startswith("_"):
                continue
            attr = getattr(torch_npu, attr_name)
            if callable(attr) and not isinstance(attr, type):
                catalog["operators"][f"torch_npu.{attr_name}"] = {
                    "name": attr_name,
                    "full_path": f"torch_npu.{attr_name}",
                    "callable": True,
                }

        # Also enumerate torch.ops.npu for low-level ops
        if hasattr(torch, "ops") and hasattr(torch.ops, "npu"):
            npu_ops = dir(torch.ops.npu)
            for op_name in sorted(npu_ops):
                if op_name.startswith("_"):
                    continue
                full_path = f"torch.ops.npu.{op_name}"
                catalog["operators"][full_path] = {
                    "name": op_name,
                    "full_path": full_path,
                    "callable": True,
                }

        # Enumerate torch.nn.functional for NPU-routable ops
        import torch.nn.functional as F
        f_attrs = dir(F)
        for attr_name in sorted(f_attrs):
            if attr_name.startswith("_"):
                continue
            attr = getattr(F, attr_name)
            if callable(attr):
                full_path = f"torch.nn.functional.{attr_name}"
                if full_path not in catalog["operators"]:
                    catalog["operators"][full_path] = {
                        "name": attr_name,
                        "full_path": full_path,
                        "callable": True,
                    }

    except ImportError as e:
        print(f"Warning: torch_npu not available: {e}", file=sys.stderr)
        catalog["error"] = f"torch_npu import failed: {e}"
    except Exception as e:
        print(f"Warning: operator discovery error: {e}", file=sys.stderr)
        catalog["error"] = str(e)

    return catalog


def load_hw_mapping(mapping_path: str) -> dict:
    """Load the known operator-to-hardware-unit mapping."""
    # The mapping is in a markdown file; we parse it into a dict.
    # For the initial implementation, use a hardcoded mapping that mirrors
    # references/operator_hw_mapping.md. This can be extended to parse the MD.

    mapping = {
        # CUBE operators
        "torch_npu.matmul": ["CUBE"],
        "torch_npu.bmm": ["CUBE"],
        "torch_npu.baddbmm": ["CUBE"],
        "torch_npu.conv2d": ["CUBE"],
        "torch_npu.conv3d": ["CUBE"],
        "torch_npu.conv_transpose2d": ["CUBE"],
        "torch_npu.linear": ["CUBE"],
        "torch_npu.addmm": ["CUBE"],
        "torch_npu.mm": ["CUBE"],
        # VECTOR operators
        "torch_npu.add": ["VECTOR"],
        "torch_npu.sub": ["VECTOR"],
        "torch_npu.mul": ["VECTOR"],
        "torch_npu.div": ["VECTOR"],
        "torch_npu.relu": ["VECTOR"],
        "torch_npu.gelu": ["VECTOR"],
        "torch_npu.silu": ["VECTOR"],
        "torch_npu.tanh": ["VECTOR"],
        "torch_npu.sigmoid": ["VECTOR"],
        "torch_npu.softmax": ["VECTOR"],
        "torch_npu.layer_norm": ["VECTOR"],
        "torch_npu.batch_norm": ["VECTOR"],
        "torch_npu.sum": ["VECTOR"],
        "torch_npu.mean": ["VECTOR"],
        "torch_npu.max": ["VECTOR"],
        "torch_npu.min": ["VECTOR"],
        "torch_npu.argmax": ["VECTOR"],
        "torch_npu.sqrt": ["VECTOR"],
        "torch_npu.exp": ["VECTOR"],
        "torch_npu.log": ["VECTOR"],
        "torch_npu.pow": ["VECTOR"],
        "torch_npu.abs": ["VECTOR"],
        "torch_npu.sin": ["VECTOR"],
        "torch_npu.cos": ["VECTOR"],
        # MTE operators
        "torch_npu.copy": ["MTE"],
        "torch_npu.transpose": ["MTE"],
        "torch_npu.permute": ["MTE"],
        "torch_npu.reshape": ["MTE"],
        "torch_npu.view": ["MTE"],
        "torch_npu.cat": ["MTE"],
        "torch_npu.split": ["MTE"],
        "torch_npu.chunk": ["MTE"],
        "torch_npu.slice": ["MTE"],
        # SCALAR operators
        "torch_npu.index_select": ["SCALAR"],
        "torch_npu.index_add": ["SCALAR"],
        "torch_npu.scatter": ["SCALAR"],
        "torch_npu.gather": ["SCALAR"],
        "torch_npu.where": ["SCALAR"],
        "torch_npu.clamp": ["SCALAR"],
        "torch_npu.masked_fill": ["SCALAR"],
        # L1/L2 intensive
        "torch_npu.sort": ["L1"],
        "torch_npu.topk": ["L1"],
    }

    # Try to load extended mapping from JSON if it exists
    if os.path.exists(mapping_path):
        try:
            with open(mapping_path) as f:
                extra = json.load(f)
                mapping.update(extra)
        except (json.JSONDecodeError, IOError):
            pass

    return mapping


def annotate_catalog(catalog: dict, mapping: dict) -> dict:
    """Annotate discovered operators with hardware unit information."""
    annotated = dict(catalog)
    for op_path, op_info in annotated.get("operators", {}).items():
        if op_path in mapping:
            op_info["hw_units"] = mapping[op_path]
        else:
            # Classify unknown operators based on name heuristics
            name_lower = op_info["name"].lower()
            if any(kw in name_lower for kw in ["matmul", "mm", "bmm", "conv", "gemm", "linear", "addmm"]):
                op_info["hw_units"] = ["CUBE"]
            elif any(kw in name_lower for kw in ["copy", "transpose", "permute", "reshape", "view", "cat", "split", "slice", "move"]):
                op_info["hw_units"] = ["MTE"]
            elif any(kw in name_lower for kw in ["index", "scatter", "gather", "where", "clamp", "masked"]):
                op_info["hw_units"] = ["SCALAR"]
            elif any(kw in name_lower for kw in ["sort", "topk", "attention", "unique"]):
                op_info["hw_units"] = ["L1"]
            else:
                op_info["hw_units"] = ["VECTOR"]  # default

    return annotated


def main():
    parser = argparse.ArgumentParser(description="Discover NPU operators at runtime")
    parser.add_argument("--output", "-o", default=None,
                        help="Output JSON file path (default: stdout)")
    parser.add_argument("--mapping", "-m", default=None,
                        help="Extended operator-to-HW mapping JSON file")
    parser.add_argument("--hw-only", default=None,
                        help="Filter: only output operators for this hardware unit (CUBE/VECTOR/SCALAR/L1/MTE)")
    args = parser.parse_args()

    catalog = discover_torch_npu_operators()
    mapping = load_hw_mapping(args.mapping) if args.mapping else load_hw_mapping("")
    catalog = annotate_catalog(catalog, mapping)

    if args.hw_only:
        filtered = {
            op_path: op_info
            for op_path, op_info in catalog.get("operators", {}).items()
            if args.hw_only in op_info.get("hw_units", [])
        }
        catalog["operators"] = filtered
        catalog["filter_hw_unit"] = args.hw_only

    catalog["operator_count"] = len(catalog.get("operators", {}))
    catalog["hw_unit_distribution"] = {}
    for op_info in catalog.get("operators", {}).values():
        for hw in op_info.get("hw_units", []):
            catalog["hw_unit_distribution"][hw] = catalog["hw_unit_distribution"].get(hw, 0) + 1

    output = json.dumps(catalog, indent=2, ensure_ascii=False)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Catalog written to {args.output} ({catalog['operator_count']} operators)")
    else:
        print(output)


if __name__ == "__main__":
    main()
