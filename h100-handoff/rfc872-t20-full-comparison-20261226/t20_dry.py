"""Dry run of every arm in every phase, compared with B0's plan, before any GPU time.

The same preflight the queue runs before each attempt, for the first seed of each (phase, arm):
AReaL's own parser accepts the configuration, every protocol control matches B0's, and B2 resolves
to the pinned preset.

usage: python t20_dry.py ROOT DRY_DIR -- RUN_ARM_ARGS...     (exit 0 = every arm would start)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import full_comparison as fc
from rl_engine.integrations.orchestrators.areal.experiments.outcome import pilot_a

PARSED = "AReaL config OK"


def first_cells(cells: list) -> list:
    seen: dict = {}
    for cell in cells:
        seen.setdefault((cell.phase, cell.arm), cell)
    return list(seen.values())


def check(plan: dict, cell, out: Path, run_args: list[str]) -> list[str]:
    args = argparse.Namespace(
        arm=cell.arm, run_id=cell.cell_id, out=out, reference=None, reference_arm=fc.NATIVE,
        reference_tree=None, allow_revision_key=list(plan.get("allowed_revision_keys") or []),
    )  # fmt: skip
    passthrough = [*run_args, "--phase", cell.phase, "--seed", str(cell.seed)]
    text = io.StringIO()
    try:
        with contextlib.redirect_stdout(text):
            result = pilot_a.preflight(args, passthrough, pilot_a._protocol(passthrough))
    except SystemExit as exc:
        return [f"dry run refused: {exc}", *text.getvalue().splitlines()[-10:]]
    result = fc.apply_expected(result, plan["expected_differences"].get(cell.arm, []))
    problems = [
        f"{diff['key']}: B0 {diff.get('reference')!r}, {cell.arm} {diff.get('candidate')!r}"
        for control in result["controls"].values()
        for diff in control["differences"]
    ]
    if text.getvalue().count(PARSED) != 2:  # the arm and B0's plan
        problems.append("AReaL's parser did not check the configuration")
    planned = out / cell.cell_id / pilot_a.PREFLIGHT / cell.cell_id
    problems += [f"preset: {line}" for line in fc.preset_check(plan, cell.arm, planned)]
    return problems


def main() -> int:
    root, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    run_args = sys.argv[sys.argv.index("--") + 1 :]
    queue = fc.Queue(root)
    plan, bad = queue.plan(), 0
    for cell in first_cells(queue.cells()):
        problems = check(plan, cell, out, run_args)
        bad += bool(problems)
        print(f"dry {cell.cell_id}: {'MATCHED' if not problems else 'NOT MATCHED'}", flush=True)
        for line in problems[:20]:
            print(f"  {line}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
