"""Verdict of one attempt (TRUSTED / NOT_TRUSTED), from its run directory.

Every arm: all planned updates, the pinned revisions, this package's RL-Kernel tree and AReaL
checkout in the driver, in Ray's workers and in the processes seen while it started, a checkpoint at
every evaluation point, consistency counts for every update, no non-finite log-probability, and
matched to its seed's B0 (or B0's plan when REF is "-"). Then:

  B0, B0+  the fused-RoPE check held on all four actor ranks; mismatches are reported, not judged;
  B1       the strict gate passed and every worker ran G1-G5 on RL-Kernel;
  B2       every worker ran the preset's groups on RL-Kernel and the others natively; mismatches are
           reported, not judged.

usage: python t20_check.py RUN_DIR REF|- PINS     (writes RUN_DIR/check.json; exit 0 = TRUSTED)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["SMOKE"])
import t19s_check as smoke  # noqa: E402

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (  # noqa: E402
    full_comparison,
    relaxed,
    revisions,
)


def expected_differences(run: Path, arm: str) -> list[str]:
    plan = smoke._json(run.parents[1] / "queue" / "plan.json") or {}
    return list((plan.get("expected_differences") or {}).get(arm) or [])


def checkpoint_updates(run: Path) -> list[int]:
    return sorted(
        int(smoke.CKPT.match(path.name).group(1)) + 1
        for path in (run / "launch" / "fileroot").rglob("epoch*globalstep*")
        if smoke.CKPT.match(path.name) and (path / "config.json").is_file()
    )


def rope_is_native(run: Path, numerics: str) -> bool:
    if numerics == "native":
        return True
    if numerics == "strict":
        return False
    groups = (smoke._json(run / relaxed.SELECTION_FILE) or {}).get("groups") or {}
    return groups.get("G1") != relaxed.RL_KERNEL


def check(run: Path, ref: str, pins: dict | None) -> dict:
    problems: list[str] = []
    record = smoke._json(run / "run_record.json") or {}
    spec = smoke._json(run / "run_spec.json") or {}
    arm_file = smoke._json(run / "arm.json") or {}
    arm, numerics = arm_file.get("name"), arm_file.get("numerics")
    planned, done = record.get("steps_planned"), record.get("steps_completed")
    facts: dict = {"arm": arm, "status": record.get("status"), "updates": f"{done}/{planned}"}
    if record.get("status") != "completed" or not planned or done != planned:
        problems.append(f"run {record.get('status')}, updates {done}/{planned}")
    if arm_file.get("launcher") != "adapter":
        problems.append(f"launcher {arm_file.get('launcher')}")
    exit_file = run / "driver-exit.txt"
    facts["driver"] = exit_file.read_text(encoding="utf-8").strip() if exit_file.is_file() else None
    if not (facts["driver"] or "").startswith("driver_exit=0 "):
        problems.append(f"driver: {facts['driver']}")
    if (run / "STOP.txt").is_file():
        problems.append((run / "STOP.txt").read_text(encoding="utf-8").strip())
    problems += smoke.import_problems(run, facts)
    snap = smoke._json(run / "revisions.json")
    if pins is None or snap is None:
        problems.append("pins.json or revisions.json missing")
    else:
        problems += [f"revision {line}" for line in revisions.check(pins, snap)]

    every = int(spec.get("checkpoint_every") or 0)
    wanted = list(range(every, int(done or 0) + 1, every)) if every else []
    facts["checkpoints"] = checkpoint_updates(run)
    missing = sorted(set(wanted) - set(facts["checkpoints"]))
    if missing or not wanted:
        problems.append(f"checkpoints missing: {missing or 'all'}")

    rows = smoke.same_version_rows(run)
    if (
        not rows
        or len(rows) != done
        or any(value is None for row in rows for value in row.values())
    ):
        problems.append("same-version counts missing for an update")
    else:
        facts["same_version"] = {key: sum(row[key] for row in rows) for key in rows[0]}
        if facts["same_version"]["nonfinite"]:
            problems.append("non-finite log-probability differences")

    ranks = smoke.fused_ranks(run)
    facts["fused_rope_ranks"] = ranks
    if rope_is_native(run, str(numerics)):
        if ranks < 4:
            problems.append(f"fused RoPE confirmed on {ranks} of 4 actor ranks")
    elif ranks:
        problems.append("fused-RoPE line in an arm that runs RL-Kernel's RoPE")
    if numerics != "native":
        problems += smoke.group_problems(run, str(arm), facts)
    if numerics == "strict":
        gate = smoke._json(run / "consistency.json") or {}
        facts["strict_gate"] = {"verdict": gate.get("verdict"), "problems": gate.get("problems")}
        if gate.get("verdict") != "PASS" or gate.get("expect") != "strict":
            problems.append(f"strict gate {gate.get('verdict')}: {gate.get('problems')}")

    prefixes = expected_differences(run, str(arm))
    for name, required in (("matching-preflight.json", True), ("matching.json", ref != "-")):
        result = smoke._json(run / name)
        if result is None:
            if required:
                problems.append(f"{name} missing")
            continue
        result = full_comparison.apply_expected(result, prefixes)
        if not result["matched"]:
            problems.append(f"{name}: not matched {result['mismatched_controls']}")
    if (run / "projection.txt").is_file():
        facts["projection"] = (run / "projection.txt").read_text(encoding="utf-8").strip()
    verdict = "NOT_TRUSTED" if problems else "TRUSTED"
    return {"verdict": verdict, "problems": problems, "facts": facts}


def main() -> int:
    run = Path(sys.argv[1])
    result = check(run, sys.argv[2], smoke._json(Path(sys.argv[3])))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (run / "check.json").write_text(text, encoding="utf-8")
    print(result["verdict"], result["problems"])
    return 0 if result["verdict"] == "TRUSTED" else 1


if __name__ == "__main__":
    sys.exit(main())
