"""Markdown tables for the task-22 SUMMARY.md, from runs/*/check.json (no hand-copied numbers).

usage: python3 rr_table.py RUNS_DIR > tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUN_COLUMNS = (
    "run", "verdict", "arm", "mode", "fusion", "actor node", "steps", "train_step",
    "recompute_logp", "step", "rollout", "update_weights", "startup s", "capture s", "consistency",
)  # fmt: skip
PROFILE_COLUMNS = (
    "run", "call", "device kernels", "rope", "attention", "mlp", "lm_head", "det all_reduce",
)  # fmt: skip


def _f(value, digits=2):
    return "" if value is None else f"{value:.{digits}f}"


def _header(columns) -> None:
    print("| " + " | ".join(columns) + " |")
    print("|" + "|".join("---" if i < 2 else "---:" for i in range(len(columns))) + "|")


def _consistency(c: dict) -> str:
    cons = c.get("consistency") or {}
    if c.get("arm") == "rlkernel":
        key = "mismatch" if c.get("mode") == "sync" else "same_mismatch"
        bad = cons.get(key)
        bad_s = "not measured" if bad is None else f"{int(bad)} {key.replace('_', '-')}"
        return f"{cons.get('verdict')}, {bad_s}"
    if cons.get("mismatch") is None:
        diff = _f(cons.get("max_abs_diff"))
        return f"{cons.get('verdict')}, mismatch not measured, max abs diff {diff}"
    differ, compared = int(cons["mismatch"]), int(cons.get("compared") or 0)
    return f"{cons.get('verdict')}, {differ} of {compared} differ"


RATIO_METRICS = ("train_step", "recompute_logp", "step_seconds", "rollout", "update_weights")
# (label, numerator run prefix, denominator run prefix)
RATIO_PAIRS = (
    ("sync: after / before", "SA-", "SB-"),
    ("sync: after / native fused", "SA-", "SN-"),
    ("sync: before / native fused", "SB-", "SN-"),
    ("async: after / before", "YA-", "YB-"),
    ("async: after / native fused", "YA-", "YN-"),
    ("async: before / native fused", "YB-", "YN-"),
    ("sync repeat: after / before", "SA2-", "SB2-"),
    ("async repeat: after / before", "YA2-", "YB2-"),
    ("r3 sync: fix / after", "SF-", "SA3-"),
    ("r3 sync: fix / native fused", "SF-", "SN3-"),
    ("r3 sync: after / native fused", "SA3-", "SN3-"),
    ("r3 async: fix / after", "YF-", "YA3-"),
    ("r3 async: fix / native fused", "YF-", "YN3-"),
    ("r3 async: after / native fused", "YA3-", "YN3-"),
)


def _means(checks, prefix):
    for c in checks:
        if c["run"].startswith(prefix) and c.get("verdict") == "TRUSTED":
            return (c.get("perf") or {}).get("means") or {}
    return None


def _ratio_table(checks) -> None:
    print("Ratios of steady-state means (trusted runs only):")
    print()
    _header(("pair",) + RATIO_METRICS)
    for label, num, den in RATIO_PAIRS:
        a, b = _means(checks, num), _means(checks, den)
        if a is None or b is None:
            continue
        cells = []
        for k in RATIO_METRICS:
            x, y = a.get(k), b.get(k)
            cells.append(f"{x / y:.3f}x" if x is not None and y else "")
        print("| " + " | ".join([label] + cells) + " |")


def main() -> int:
    checks = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*/check.json"))]
    _header(RUN_COLUMNS)
    for c in checks:
        perf = c.get("perf") or {}
        m = perf.get("means") or {}
        row = [
            c["run"], c["verdict"], c.get("arm"), c.get("mode"),
            "fused" if c.get("native_rope_fusion") else "", c.get("actor_node"), c.get("steps"),
            _f(m.get("train_step"), 3), _f(m.get("recompute_logp"), 3), _f(m.get("step_seconds")),
            _f(m.get("rollout")), _f(m.get("update_weights")), _f(perf.get("startup_seconds"), 0),
            _f(perf.get("capture_seconds"), 0), _consistency(c),
        ]  # fmt: skip
        print("| " + " | ".join(str(v) for v in row) + " |")
    print()
    print("Profiles (rank 0, actor version 3; GPU time of each range in seconds):")
    print()
    _header(PROFILE_COLUMNS)
    for c in checks:
        for stem, p in sorted((c.get("profile") or {}).items()):
            r = p.get("ranges_device_s") or {}
            row = [c["run"], stem, _f(p.get("device_kernel_s"))]
            row += [_f(r.get(k)) for k in ("rope", "attention", "mlp", "lm_head")]
            row.append(_f(r.get("det_collective.all_reduce")))
            print("| " + " | ".join(row) + " |")
    print()
    _ratio_table(checks)
    print()
    print("Fused-RoPE evidence (largest per-file line count = actor ranks seen; 4 expected):")
    print()
    for c in checks:
        if c.get("native_rope_fusion"):
            lines = (c.get("fusion_lines") or {}).get("max_per_file")
            print(f"- {c['run']}: {json.dumps(lines)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
