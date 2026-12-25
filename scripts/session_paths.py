#!/usr/bin/env python3
"""
Session-aware path helpers for the npu-pressure-test skill.

Every Claude conversation (session) gets its OWN results subtree so that
results from different conversations never collide:

    results/<machine_id>/session_<YYYYMMDD>_<sid8>/round_NNN/...

The session key comes from the CLAUDE_CODE_SESSION_ID environment variable,
which is injected by the harness for every conversation. Date prefix keeps the
list sortable; the 8-char session suffix guarantees same-day / different-session
collisions can't happen.

These helpers are ONLY for the generator scripts (seed_roundN.py, explorer.py)
and any orchestration glue. The heavy scripts (operator_harness.py,
result_analyzer.py) stay path-agnostic: they receive concrete paths via -i / -o
and never import this module. That keeps the path *convention* in one place
(here + SKILL.md) instead of scattered across every script.
"""
import json
import os
import time


def _session_id(session_id=None):
    """Return the active session id, falling back to CLAUDE_CODE_SESSION_ID
    then 'nosession' (so a stray run outside Claude still produces a stable,
    non-colliding dir instead of crashing)."""
    if session_id:
        return session_id
    return os.environ.get("CLAUDE_CODE_SESSION_ID", "nosession")


def _sid8(session_id=None):
    """8-char fingerprint of the session id (digits only, no dashes)."""
    return _session_id(session_id).replace("-", "")[:8]


def deterministic_instance_id(prefix, operators, input_configs, execution_mode,
                              stream_count, operator_config=None):
    """Build a STABLE instance_id from the test case's defining fields.

    instance_id must be reproducible: a seed generator re-run should emit the
    SAME id for the SAME test case, so the produced instances.json stays
    consistent with the results.jsonl the harness wrote from a prior run (the
    analyzer joins results ↔ instances by instance_id). A random uuid would
    change every run and silently break that join.

    The id fingerprints operator(s) + every input's shape/dtype + mode +
    stream count + operator_config. Two genuinely different test cases hash
    differently; the same case is idempotent across re-runs.
    """
    import hashlib
    sig = json.dumps({
        "operators": list(operators),
        "inputs": [
            {"shape": list(ic.get("shape", [])),
             "dtype": ic.get("dtype", ""),
             "distribution": ic.get("distribution", ""),
             # distribution_params MUST be in the signature: two inputs that differ
             # ONLY by distribution_params (e.g. sparse_uniform zero_fraction=0.3 vs
             # 0.9) are genuinely different test cases and must hash to different ids.
             # Omitting it made zero_fraction variants collide (R16 zf0.5/0.8 merged).
             "distribution_params": ic.get("distribution_params", {})}
            for ic in input_configs
        ],
        "mode": execution_mode,
        "streams": stream_count,
        "operator_config": operator_config or {},
    }, sort_keys=True, ensure_ascii=False)
    h = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{h}"


def session_dir(machine_id, results_root="results", session_id=None, date_str=None):
    """Per-session results dir: results/<machine_id>/session_<YYYYMMDD>_<sid8>/.

    date_str overrides today's local date (useful for tests / back-filling)."""
    sid8 = _sid8(session_id)
    ds = date_str or time.strftime("%Y%m%d")  # local date, stable within a day
    return os.path.join(results_root, machine_id, f"session_{ds}_{sid8}")


def round_dir(machine_id, round_num, results_root="results", **kw):
    """Dir for one round: <session_dir>/round_NNN/ (zero-padded to 3)."""
    return os.path.join(
        session_dir(machine_id, results_root=results_root, **kw),
        f"round_{round_num:03d}",
    )


def co_located_round_dir(round_num, caller_file, results_root=None):
    """Resolve a round dir from the CALLING script's own location, not the env.

    Seed generators (seed_roundN.py) are co-located inside their own
    session_xxx/round_NNN/ dir alongside their instances.json. When such a
    script runs, it must write back to ITS OWN session dir — NOT the
    $CLAUDE_CODE_SESSION_ID of whoever happens to run it (which may be a
    different conversation re-running an old seed).

    So: if `caller_file` already lives under a `session_<date>_<sid8>/round_NNN/`
    path, return that exact round dir. Otherwise fall back to the normal
    env-based round_dir() (for seeds still living in scripts/ or run ad hoc).

    `caller_file` should be `__file__` from the generator. `results_root`, when
    given, is only used to derive machine_id for the fallback; a co-located
    script's path already pins machine_id and session, so it's optional.
    """
    here = os.path.dirname(os.path.abspath(caller_file))
    parts = here.split(os.sep)
    # Find a "round_NNN" segment whose parent is a session_xxx dir.
    for i, p in enumerate(parts):
        if p.startswith("round_") and p == f"round_{round_num:03d}" and i > 0 \
                and parts[i - 1].startswith("session_"):
            return os.sep.join(parts[: i + 1])
    # Fallback: env-based. Need a machine_id — sniff it from the path if possible.
    mid = None
    for j, p in enumerate(parts):
        if p.startswith("session_") and j > 0:
            mid = parts[j - 1]
            break
    if mid is None:
        mid = os.environ.get("NPU_TEST_MACHINE_ID", "MACHINE_ID")
    root = results_root or _default_results_root(caller_file)
    return round_dir(mid, round_num, results_root=root)


def _default_results_root(caller_file):
    """Skill root (dir containing SKILL.md) + 'results'. Walks up from caller."""
    d = os.path.dirname(os.path.abspath(caller_file))
    while d != "/" and not os.path.exists(os.path.join(d, "SKILL.md")):
        d = os.path.dirname(d)
    return os.path.join(d, "results")


def control_dir(machine_id, round_num, good_device, results_root="results", **kw):
    """Healthy-card control dir for a round: <session_dir>/round_NNN_control_device<good>/."""
    return os.path.join(
        session_dir(machine_id, results_root=results_root, **kw),
        f"round_{round_num:03d}_control_device{good_device}",
    )


def legacy_dir(machine_id, results_root="results"):
    """Where pre-session-isolation historical rounds live."""
    return os.path.join(results_root, machine_id, "session_legacy")


def latest_session_dir(machine_id, results_root="results"):
    """Pick the most recent session dir under a machine (for Phase 0 history
    loading). Considers both session_<date>_<sid8>/ dirs (sorted by name) and
    session_legacy/ as a fallback. Returns None if none exist."""
    base = os.path.join(results_root, machine_id)
    if not os.path.isdir(base):
        return None
    sessions = sorted(
        d for d in os.listdir(base)
        if d.startswith("session_") and os.path.isdir(os.path.join(base, d))
    )
    # session_legacy sorts before any session_<date>_* (l < any digit), so drop
    # it from the "latest real session" ranking but keep it as the final fallback.
    real = [s for s in sessions if s != "session_legacy"]
    chosen = real[-1] if real else ("session_legacy" if sessions else None)
    return os.path.join(base, chosen) if chosen else None


if __name__ == "__main__":
    # Tiny self-check when run directly: prints the dirs it would use.
    m = os.environ.get("NPU_TEST_MACHINE_ID", "MACHINE_ID")
    print("session_id      :", _session_id())
    print("sid8            :", _sid8())
    print("session_dir     :", session_dir(m))
    print("round_dir(3)    :", round_dir(m, 3))
    print("control_dir(3,0):", control_dir(m, 3, 0))
    print("legacy_dir      :", legacy_dir(m))
    ld = latest_session_dir(m)
    print("latest_session  :", ld if ld else "(none yet)")
