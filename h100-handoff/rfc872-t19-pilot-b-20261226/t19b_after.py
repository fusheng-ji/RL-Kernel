"""Final records of the B2 run, also when it was stopped or crashed.

pilot_a.py writes them when run_arm returns; a stopped run never gets there.

usage: python t19b_after.py RUN_DIR none|limit    (which stop this package made)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import capture, pilot_a
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol


def after(run: Path, own_stop: str) -> str:
    launch = run / "launch" / "run.json"
    if not launch.is_file():
        return "never launched"
    state = json.loads(launch.read_text(encoding="utf-8"))
    # Only a limit stop is a timeout. A stop by hand stays "running", which capture calls cancelled.
    if own_stop == "limit" and state.get("status") == "running":
        text = json.dumps({**state, "status": "timeout"}, indent=2, sort_keys=True) + "\n"
        launch.write_text(text, encoding="utf-8")
    record = capture.capture(run)
    capture.write_record(run, record)
    if not (run / "matching.json").is_file() and record["steps_completed"]:
        args = argparse.Namespace(
            arm="B2", run_id=run.name, out=run.parent, allow_revision_key=[],
            reference=Path(os.environ["T19B_REF"]),
            reference_tree=Path(os.environ["T19B_REF_TREE"]),
        )  # fmt: skip
        pilot_a.after_run(args, load_protocol(os.environ["T19B_PROTOCOL"]))
    return str(record["status"])


if __name__ == "__main__":
    print("after:", after(Path(sys.argv[1]), sys.argv[2]))
