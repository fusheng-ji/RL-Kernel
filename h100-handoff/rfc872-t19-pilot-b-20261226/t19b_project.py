"""Projected minutes of a running attempt: elapsed + remaining updates x its mean steady update,
+10 %. Prints whole minutes (0 while there are too few updates).

usage: python3 t19b_project.py STATS_JSONL RUN_SPEC_JSON ELAPSED_SECONDS
"""

import json
import statistics
import sys


def project(lines, planned: int, elapsed_s: float) -> int:
    walls = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:  # a line being written
            continue
        if row.get("index", 0) == 0 and "wall_time" in row:
            walls[int(row["global_step"])] = float(row["wall_time"])
    times = [walls[key] for key in sorted(walls)]
    gaps = [after - before for before, after in zip(times[1:], times[2:])]  # not the first update
    if not gaps:
        return 0
    remaining = max(0, planned - len(times))
    return int((elapsed_s + remaining * statistics.fmean(gaps)) / 60 * 1.10) + 1


if __name__ == "__main__":
    with open(sys.argv[1]) as stats, open(sys.argv[2]) as spec:
        print(project(stats, int(json.load(spec)["steps"]), float(sys.argv[3])))
