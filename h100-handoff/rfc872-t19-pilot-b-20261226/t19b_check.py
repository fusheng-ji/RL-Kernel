"""Verdict of the B2 run (TRUSTED / NOT_TRUSTED), from its run directory.

All 300 updates, the pinned revisions, this package's RL-Kernel tree and AReaL checkout in the
driver, in Ray's workers and in the processes seen while it started, a checkpoint every 10 updates,
consistency counts for every update, no non-finite log-probability, the pinned preset, every worker
running G1, G3 and G4 on RL-Kernel and G2 and G5 natively, and matched to pilot a's B0 before and
after the run. Same-version mismatches are reported, not judged.

usage: python t19b_check.py RUN_DIR PINS     (writes RUN_DIR/check.json; exit 0 = TRUSTED)
       python t19b_check.py --preset RUN_DIR (only: is this the pinned preset?)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["SMOKE"])
import t19s_check as smoke  # noqa: E402

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (  # noqa: E402
    relaxed,
    revisions,
)

GROUPS = {"G1": "rl_kernel", "G2": "native", "G3": "rl_kernel", "G4": "rl_kernel", "G5": "native"}


def preset_problems(run: Path) -> list[str]:
    record = smoke._json(run / relaxed.SELECTION_FILE) or {}
    preset = record.get("preset") or {}
    wanted = {
        "name": os.environ["T19B_PRESET"],
        "sha256": os.environ["T19B_PRESET_SHA256"],
    }
    out = [f"preset {key}: {preset.get(key)}" for key in wanted if preset.get(key) != wanted[key]]
    if record.get("groups") != GROUPS:
        out.append(f"preset groups: {record.get('groups')}")
    return out


def checkpoint_updates(run: Path) -> set[int]:
    return {
        int(smoke.CKPT.match(path.name).group(1)) + 1
        for path in (run / "launch" / "fileroot").rglob("epoch*globalstep*")
        if smoke.CKPT.match(path.name) and (path / "config.json").is_file()
    }


def check(run: Path, pins: dict | None) -> dict:
    problems: list[str] = []
    record = smoke._json(run / "run_record.json") or {}
    spec = smoke._json(run / "run_spec.json") or {}
    planned, done = record.get("steps_planned"), record.get("steps_completed")
    facts: dict = {"arm": spec.get("arm"), "status": record.get("status")}
    facts["updates"] = f"{done}/{planned}"
    if record.get("status") != "completed" or not planned or done != planned:
        problems.append(f"run {record.get('status')}, updates {done}/{planned}")
    if (spec.get("arm"), spec.get("phase"), spec.get("seed")) != ("B2", "pilot_b", 1):
        problems.append(f"not pilot b's B2 seed 1: {spec.get('arm')}, {spec.get('phase')}")
    if record.get("deviations_from_protocol"):
        problems.append(f"deviations from the protocol: {record['deviations_from_protocol']}")
    if (smoke._json(run / "arm.json") or {}).get("launcher") != "adapter":
        problems.append("not the adapter launcher")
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
    wanted = set(range(every, int(done or 0) + 1, every)) if every else set()
    missing = sorted(wanted - checkpoint_updates(run))
    if missing or not wanted:
        problems.append(f"checkpoints missing: {missing or 'all'}")

    rows = smoke.same_version_rows(run)
    if not rows or len(rows) != done or any(v is None for row in rows for v in row.values()):
        problems.append("same-version counts missing for an update")
    else:
        facts["same_version"] = {key: sum(row[key] for row in rows) for key in rows[0]}
        if facts["same_version"]["nonfinite"]:
            problems.append("non-finite log-probability differences")

    if smoke.fused_ranks(run):
        problems.append("fused-RoPE line in an arm that runs RL-Kernel's RoPE")
    problems += preset_problems(run)
    problems += smoke.group_problems(run, "B2", facts)
    for name in ("matching-preflight.json", "matching.json"):
        result = smoke._json(run / name)
        if result is None:
            problems.append(f"{name} missing")
        elif not result["matched"]:
            problems.append(f"{name}: not matched {result['mismatched_controls']}")
    if (run / "projection.txt").is_file():
        facts["projection"] = (run / "projection.txt").read_text(encoding="utf-8").strip()
    verdict = "NOT_TRUSTED" if problems else "TRUSTED"
    return {"verdict": verdict, "problems": problems, "facts": facts}


def main() -> int:
    if sys.argv[1] == "--preset":
        problems = preset_problems(Path(sys.argv[2]))
        print("preset: " + ("OK" if not problems else f"NOT THE PINNED ONE {problems}"))
        return 1 if problems else 0
    run = Path(sys.argv[1])
    result = check(run, smoke._json(Path(sys.argv[2])))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (run / "check.json").write_text(text, encoding="utf-8")
    print(result["verdict"], result["problems"])
    return 0 if result["verdict"] == "TRUSTED" else 1


if __name__ == "__main__":
    sys.exit(main())
