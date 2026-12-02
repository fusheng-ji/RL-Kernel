"""One G6 run directory -> JSON: gates per step, median phase times over steps 2..N, peak memory
per GPU and node.

usage: summarize_g6.py <RUN>
"""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
log = (run / "train.log").read_text(errors="replace") if (run / "train.log").exists() else ""
steps = {}
for line in log.splitlines():
    m = re.search(r"\bstep:(\d+) ", line)
    if not m or "timing_s/step:" not in line:
        continue
    vals = dict(re.findall(r"(\S+?):(-?[0-9.eE+-]+|nan|inf)(?=\s|$)", line[m.start() :]))
    parsed = {}
    for k, v in vals.items():
        try:
            parsed[k] = float(v)
        except ValueError:
            pass
    steps[int(m.group(1))] = parsed
phases = ["step", "gen", "old_log_prob", "update_actor", "update_weights"]
steady = [s for s in sorted(steps) if s >= 2]
median = {
    p: round(statistics.median(steps[s][f"timing_s/{p}"] for s in steady), 2)
    for p in phases
    if steady and all(f"timing_s/{p}" in steps[s] for s in steady)
}
gate_keys = [
    "rollout_corr/rlk_velocity_mismatch",
    "rollout_corr/rlk_mean_mismatch",
    "rollout_corr/rlk_digests_compared",
    "actor/rollout_corr/rlk_train_velocity_mismatch",
    "actor/rollout_corr/rlk_train_mean_mismatch",
    "rollout_corr/logprob_abs_diff_mean",
    "rollout_corr/logprob_abs_diff_max",
]
gates = {s: {k: steps[s][k] for k in gate_keys if k in steps[s]} for s in sorted(steps)}
peaks = {}
for f in sorted(run.glob("smi_node*.csv")):
    node = f.stem.replace("smi_", "")
    per = {}
    for row in csv.reader(f.open()):
        if len(row) == 2 and row[1].strip().isdigit():
            per[row[0].strip()] = max(per.get(row[0].strip(), 0), int(row[1]))
    peaks[node] = per
rr = any("rlk_digests_compared" in k for g in gates.values() for k in g)
rr_pass = rr and all(
    g.get("rollout_corr/rlk_velocity_mismatch", 1) == 0
    and g.get("rollout_corr/rlk_mean_mismatch", 1) == 0
    and g.get("rollout_corr/rlk_digests_compared", 0) > 0
    for g in gates.values()
)
print(
    json.dumps(
        {
            "steps_logged": sorted(steps),
            "median_steps_2_on_s": median,
            "rr_gate_pass": rr_pass if rr else None,
            "gates": gates,
            "peak_mib": peaks,
        },
        indent=1,
    )
)
