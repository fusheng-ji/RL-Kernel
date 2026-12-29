"""Final records of an attempt, also for one that was stopped or crashed.

`full_comparison launch` writes them when run_arm returns. A stopped run never gets there, and a
worker that is killed writes no readback, so the complete strict gate would call every stopped or
crashed strict run a gate failure. For a run that did not complete, the gate therefore judges the
mismatch counts of the updates it has and leaves the readbacks pending.

usage: python t20_after.py RUN_DIR REF|- none|gate|limit    (last: which stop this package made)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    capture,
    consistency_gate,
    matching,
)
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol

GATE = "consistency.json"


def _write(path: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    path.write_text(text, encoding="utf-8")


def after(run: Path, ref: str, own_stop: str) -> str:
    launch = run / "launch" / "run.json"
    if not launch.is_file():
        return "never launched"
    state = json.loads(launch.read_text(encoding="utf-8"))
    # Only a limit stop is a timeout. A stop by hand stays "running", which capture calls cancelled.
    if own_stop == "limit" and state.get("status") == "running":
        _write(launch, {**state, "status": "timeout"})
    record = capture.capture(run)
    capture.write_record(run, record)
    if record["status"] != "completed":
        (run / GATE).unlink(missing_ok=True)  # launch's complete check, if it got that far
        if record["steps_completed"]:
            arm = json.loads((run / "arm.json").read_text(encoding="utf-8"))
            expect = consistency_gate.expectation_for(arm)
            _write(
                run / GATE, consistency_gate.gate_run(run, expect=expect, require_readback=False)
            )
    if ref != "-" and not (run / "matching.json").is_file() and record["steps_completed"]:
        result = matching.compare(
            matching.RunArtefacts.from_dir(Path(ref)),
            matching.RunArtefacts.from_dir(run),
            protocol=load_protocol(None),
        )
        _write(run / "matching.json", {**result, "stage": "after_run"})
    return str(record["status"])


if __name__ == "__main__":
    print("after:", after(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
