#!/usr/bin/env python3
"""
Autopilot configuration for the npu-pressure-test skill.

PURPOSE
-------
The pressure-test workflow has several "ask the user" decision points (pick the
test-case set for the next round, collect steering hints, ask continue/stop). In
a long, multi-round, unattended pressure run the user cannot babysit every one.

Autopilot mode changes that contract:

  OFF (default) — every decision point WAITS for the user, exactly like before.
  ON            — every decision point ADOPTS Claude's recommended option
                  IMMEDIATELY and proceeds, without waiting.

There is intentionally NO timeout fallback: OFF means "wait forever", ON means
"don't wait at all". The choice is explicit and owned by the user (a slash
command or a /npu-pressure-test argument), never guessed by a timer.

STATE
-----
State is persisted to a JSON file under the skill so it survives across Claude
sessions on this machine:

    <skill_root>/_state/autopilot.json   ->   {"enabled": <bool>}

CLI
---
    python autopilot_config.py --on        # enable autopilot
    python autopilot_config.py --off       # disable autopilot (default)
    python autopilot_config.py --status    # print current state
    python autopilot_config.py --state     # machine-readable: "on" / "off"

Used by the slash commands (commands/autopilot-*.md).
"""
import argparse
import json
import os

_DEFAULT = {"enabled": False}


def _skill_root(start=None):
    """Walk up from `start` (defaults to this file's dir) to the dir holding SKILL.md."""
    d = os.path.dirname(os.path.abspath(start or __file__))
    while d != "/" and not os.path.exists(os.path.join(d, "SKILL.md")):
        d = os.path.dirname(d)
    return d


def _state_path():
    return os.path.join(_skill_root(), "_state", "autopilot.json")


def read_state():
    """Return the persisted state dict (always includes 'enabled')."""
    p = _state_path()
    if os.path.exists(p):
        try:
            with open(p) as f:
                st = json.load(f)
            if isinstance(st, dict) and "enabled" in st:
                return st
        except (json.JSONDecodeError, OSError):
            pass
    return dict(_DEFAULT)


def is_enabled():
    """The single entry point the orchestration logic should call:
    True => adopt the recommended option at each decision point and proceed."""
    return bool(read_state().get("enabled", False))


def write_state(enabled):
    """Persist enabled (bool). Creates _state/ if needed."""
    p = _state_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump({"enabled": bool(enabled)}, f, indent=2)
    return bool(enabled)


def main():
    ap = argparse.ArgumentParser(description="npu-pressure-test autopilot switch")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--on", action="store_true", help="enable autopilot (unattended: adopt recommended options)")
    grp.add_argument("--off", action="store_true", help="disable autopilot (wait for user, default)")
    grp.add_argument("--status", action="store_true", help="print human-readable status")
    grp.add_argument("--state", action="store_true", help="print machine-readable 'on'/'off'")
    args = ap.parse_args()

    if args.on:
        write_state(True)
        print("autopilot: ON (unattended — decision points adopt the recommended option immediately)")
        return
    if args.off:
        write_state(False)
        print("autopilot: OFF (default — decision points wait for user input)")
        return
    if args.state:
        # machine-readable single token
        print("on" if is_enabled() else "off")
        return
    # default (no flag) or --status: human-readable one-liner
    if is_enabled():
        print("autopilot: ON  (unattended — adopts recommended options, no waiting)")
    else:
        print("autopilot: OFF (default — decision points wait for user input)")


if __name__ == "__main__":
    main()
