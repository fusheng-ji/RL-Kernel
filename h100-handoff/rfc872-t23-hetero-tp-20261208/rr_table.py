"""Markdown table for the task-23 SUMMARY.md, from runs/*/check.json (no hand-copied numbers).

usage: python3 rr_table.py RUNS_DIR > tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

COLUMNS = (
    "run", "verdict", "expect", "expectation", "mode", "train TP/CP", "rollout TP x DP",
    "canonical TP / vocab", "consistency", "compared", "mismatching", "same-version",
    "same-version mismatching", "mixed-seq same-version", "mixed mismatching", "max abs diff",
    "train_step s", "startup s", "step-1 reserved GiB", "OOM in use GiB",
)  # fmt: skip


def _n(value) -> str:
    return "" if value is None else str(int(value))


def _f(value, digits=3) -> str:
    return "" if value is None else f"{value:.{digits}g}"


def main() -> int:
    runs = Path(sys.argv[1])
    checks = []
    for path in sorted(runs.glob("*/check.json")):
        try:
            checks.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as exc:
            checks.append({"run": path.parent.name, "verdict": f"unreadable check.json: {exc}"})
    print("| " + " | ".join(COLUMNS) + " |")
    print("|" + "|".join("---" for _ in COLUMNS) + "|")
    for c in checks:
        cons = c.get("consistency") or {}
        env = c.get("canonical_asked") or {}
        canonical = (
            f"{env.get('RL_KERNEL_STRICT_CANONICAL_TP')} / "
            f"{env.get('RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE')}"
            if any(env.values())
            else "unset"
        )
        means = (c.get("perf") or {}).get("means") or {}
        mem = c.get("memory") or {}
        row = (
            c.get("run"), c.get("verdict"), c.get("expect"), c.get("expectation"), c.get("mode"),
            f"{c.get('train_tp')}/{c.get('train_cp')}",
            f"{c.get('rollout_tp')} x {c.get('rollout_dp')}", canonical, cons.get("verdict"),
            _n(cons.get("compared")), _n(cons.get("mismatch")), _n(cons.get("same_version")),
            _n(cons.get("same_mismatch")), _n(cons.get("mixed_same_version")),
            _n(cons.get("mixed_same_mismatch")), _f(cons.get("max_abs_diff")),
            _f(means.get("train_step")), _f((c.get("perf") or {}).get("startup_seconds")),
            _f(mem.get("step1_reserved_gib_max"), 4), _f(mem.get("oom_in_use_gib_max"), 4),
        )  # fmt: skip
        print("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    problems = [(c.get("run"), p) for c in checks for p in c.get("problems") or []]
    if problems:
        print("\nProblems (health gates):\n")
        for run, problem in problems:
            print(f"- {run}: {problem}")
    errors = [(c.get("run"), e) for c in checks for e in c.get("trainer_error_lines") or []]
    if errors:
        print("\nTrainer error lines (last 10 per failed run):\n")
        for run, line in errors:
            print(f"- {run}: `{line}`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
