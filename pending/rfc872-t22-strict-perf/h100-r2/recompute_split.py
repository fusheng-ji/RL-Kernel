"""Split AReaL's recompute_logp timer into "before the forward" and "the forward" for each step.

The forward starts when Megatron rank 0 logs its micro-batch split (`#microbatch: ...`) and ends when
the controller logs `Memory-Usage recompute logp`. The timer value (`timeperf/recompute_logp` in
perf.json) minus that forward time is the host-side part before the forward: fetching and packing the
batch. A step ends at `Train step N/... done`.

usage: python recompute_split.py OUT_JSON RUN_DIR [RUN_DIR ...]
  RUN_DIR  runs/<run> on the results branch (reads run/<arm>/trainer.log and run/perf.json)
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"(\d{8}-\d\d:\d\d:\d\d\.\d{3})")
DONE = re.compile(r"Train step \d+/\d+ done")


def seconds(stamp: str) -> float:
    return dt.datetime.strptime(stamp, "%Y%m%d-%H:%M:%S.%f").timestamp()


def split(run_dir: str) -> dict:
    (log,) = glob.glob(f"{run_dir}/run/*/trainer.log")
    events = []
    for line in open(log, errors="replace"):
        line = ANSI.sub("", line)
        m = STAMP.search(line)
        if not m:
            continue
        if "MegatronEngine Rank 0] INFO: #microbatch" in line:
            events.append((seconds(m.group(1)), "microbatch"))
        elif "Memory-Usage recompute logp" in line:
            events.append((seconds(m.group(1)), "recompute_done"))
        elif DONE.search(line):
            events.append((seconds(m.group(1)), "step_done"))
    events.sort()
    forward, first_mb = [], None
    for t, kind in events:
        if kind == "microbatch" and first_mb is None:
            first_mb = t
        elif kind == "recompute_done":
            forward.append(round(t - first_mb, 3))
        elif kind == "step_done":
            first_mb = None
    (arm,) = json.load(open(f"{run_dir}/run/perf.json")).values()
    timer = [s["timeperf/recompute_logp"] for s in arm["per_step"]]
    assert len(forward) == len(timer), (run_dir, len(forward), len(timer))
    return {
        "timer_s": [round(v, 3) for v in timer],
        "forward_s": forward,
        "before_forward_s": [round(a - b, 3) for a, b in zip(timer, forward)],
    }


def main() -> None:
    out, *runs = sys.argv[1:]
    result = {os.path.basename(r.rstrip("/")): split(r) for r in runs}
    json.dump(result, open(out, "w"), indent=1)
    for name, d in result.items():
        print(name, "forward", d["forward_s"], "before_forward", d["before_forward_s"])


if __name__ == "__main__":
    main()
