"""Minutes a 300-update B1 run needs, for the queue's time checks (stdlib only, login node).

  t18_project.py from-b0 B0_RUN_RECORD STEPS RATIO       before B1 starts: B0's start-up, its
      steady step time x RATIO (the protocol's prototype strict/native async step-time ratio)
      for STEPS updates, and B0's checkpoint-save time; +15 % margin
  t18_project.py running STATS RUN_SPEC ELAPSED_S        while B1 runs: elapsed + remaining
      updates x the mean of B1's own steady updates so far; +10 % margin

Prints whole minutes.
"""

from __future__ import annotations

import json
import statistics
import sys


def from_b0(record_path: str, steps: int, ratio: float) -> int:
    record = json.load(open(record_path))
    steady = [s["duration_s"] - s["excluded_s"] for s in record["steps"][1:]]
    saves = sum(s["timeperf"].get("save", 0.0) for s in record["steps"])
    saves_per_update = saves / max(1, len(record["steps"]))
    seconds = (record.get("startup_s") or 0.0) + steps * (
        statistics.fmean(steady) * ratio + saves_per_update
    )
    return int(seconds / 60 * 1.15) + 1


def running(stats_path: str, spec_path: str, elapsed_s: float) -> int:
    rows = {}
    for line in open(stats_path):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("index", 0) == 0 and "wall_time" in row:
            rows[int(row["global_step"])] = float(row["wall_time"])
    walls = [rows[k] for k in sorted(rows)]
    gaps = [b - a for a, b in zip(walls[1:], walls[2:])]  # skip the first update
    planned = int(json.load(open(spec_path))["steps"])
    remaining = max(0, planned - len(walls))
    seconds = elapsed_s + remaining * (statistics.fmean(gaps) if gaps else 0.0)
    return int(seconds / 60 * 1.10) + 1


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "from-b0":
        print(from_b0(sys.argv[2], int(sys.argv[3]), float(sys.argv[4])))
    elif mode == "running":
        print(running(sys.argv[2], sys.argv[3], float(sys.argv[4])))
    else:
        sys.exit(f"unknown mode {mode}")
