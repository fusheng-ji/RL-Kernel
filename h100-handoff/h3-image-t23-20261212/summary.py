# SPDX-License-Identifier: Apache-2.0
"""T23 summary: T22's summary.py (the stock arm's) plus the R/R gates, from the run's train.log.

    python summary.py <OUT> <STEPS>

Writes <OUT>/steps.csv (one row per logged step), <OUT>/summary.json, and prints the
summary. T22's gates (train exit 0, steps 1..STEPS each logged once, every step's timing
finite, no non-finite gradient step) plus ``rr_gate_pass_every_step``: at every step the
old-log-prob replay compared every SDE step of every trajectory with the rollout and no input,
velocity or prev_sample_mean digest differed; and ``rr_no_mismatch``: summed over the run, no
rollout replay and no training-pass replay differed, and both compared at least one digest.
Standard library only; no path, host or user
name is written.
"""

import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

out = Path(sys.argv[1])
steps_wanted = int(sys.argv[2])
KEYS = [
    "timing_s/step",
    "timing_s/gen",
    "timing_s/old_log_prob",
    "timing_s/update_actor",
    "timing_s/update_weights",
    "timing_s/feed",
    "rollout_corr/logprob_abs_diff_mean",
    "rollout_corr/logprob_abs_diff_max",
    "rollout_corr/log_ppl_abs_diff",
    "rollout_corr/kl",
    "actor/ppo_kl",
    "actor/grad_norm",
    "actor/pg_clipfrac",
    "critic/rewards/mean",
    "critic/rewards/std_mean",
    "train/nonfinite_grad_steps",
    "rollout_corr/rr_gate_pass",
    "rollout_corr/rlk_digests_compared",
    "rollout_corr/rlk_input_mismatch",
    "rollout_corr/rlk_velocity_mismatch",
    "rollout_corr/rlk_mean_mismatch",
    "actor/rollout_corr/rlk_train_digests_compared",
    "actor/rollout_corr/rlk_train_velocity_mismatch",
    "actor/rollout_corr/rlk_train_mean_mismatch",
]
NUM = re.compile(r"([\w/.@\-]+):(-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf)(?= - |\s*$)")

rows: dict[int, dict[str, float]] = {}
dupes = 0
log = (out / "train.log").read_text(errors="replace")
for line in log.splitlines():
    m = re.search(r"step:(\d+) - ", line)
    if not m:
        continue
    step = int(m.group(1))
    vals = {k: float(v) for k, v in NUM.findall(line[m.start() :]) if k in KEYS}
    if step in rows:
        dupes += 1
    rows[step] = vals

rc_text = (
    (out / "train_rc.txt").read_text() if (out / "train_rc.txt").exists() else "train exit=missing"
)
rc = rc_text.strip().split("=")[-1]
logged = sorted(rows)
with open(out / "steps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step"] + KEYS)
    for s in logged:
        w.writerow([s] + [rows[s].get(k, "") for k in KEYS])


def col(key, lo=1):
    return [rows[s][key] for s in logged if s >= lo and key in rows[s]]


def med(key, lo=2):
    v = col(key, lo)
    return round(st.median(v), 3) if v else None


timing_finite = all(math.isfinite(rows[s].get("timing_s/step", float("nan"))) for s in logged)
nonfinite = sum(col("train/nonfinite_grad_steps"))
gates = {
    "train_exit_0": rc == "0",
    "steps_1_to_N_logged_once": logged == list(range(1, steps_wanted + 1)) and dupes == 0,
    "step_timing_finite": bool(logged) and timing_finite,
    "no_nonfinite_grad_step": nonfinite == 0,
    "rr_gate_pass_every_step": bool(logged)
    and all(
        rows[s].get("rollout_corr/rr_gate_pass") == 1.0
        for s in range(1, steps_wanted + 1)
        if s in rows
    )
    and len(col("rollout_corr/rr_gate_pass")) == steps_wanted,
    "rr_no_mismatch": sum(col("rollout_corr/rlk_digests_compared")) > 0
    and sum(col("actor/rollout_corr/rlk_train_digests_compared")) > 0
    and not any(
        sum(col(k))
        for k in (
            "rollout_corr/rlk_input_mismatch",
            "rollout_corr/rlk_velocity_mismatch",
            "rollout_corr/rlk_mean_mismatch",
            "actor/rollout_corr/rlk_train_velocity_mismatch",
            "actor/rollout_corr/rlk_train_mean_mismatch",
        )
    ),
}
reward = col("critic/rewards/mean")
lp_max = col("rollout_corr/logprob_abs_diff_max")
lp_mean = col("rollout_corr/logprob_abs_diff_mean")
peaks = {}
if (out / "smi.csv").exists():
    for line in (out / "smi.csv").read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            peaks[parts[0]] = max(peaks.get(parts[0], 0), int(parts[1]))
host_peak = None
if (out / "host-used-mib.csv").exists():
    used = [
        int(x.split(",")[1]) for x in (out / "host-used-mib.csv").read_text().split() if "," in x
    ]
    host_peak = max(used) if used else None
summary = {
    "ok": all(gates.values()),
    "gates": gates,
    "train_exit": rc,
    "steps_logged": len(logged),
    "first_step": logged[0] if logged else None,
    "last_step": logged[-1] if logged else None,
    "median_steps_2_on_s": {k.split("/")[-1]: med(k) for k in KEYS[:5]},
    "step_1_s": rows.get(1, {}).get("timing_s/step"),
    "total_step_s": round(sum(col("timing_s/step")), 1),
    "logprob_abs_diff_max_per_step": (
        {"min": min(lp_max), "median": st.median(lp_max), "max": max(lp_max)} if lp_max else None
    ),
    "logprob_abs_diff_mean_per_step": (
        {"min": min(lp_mean), "median": st.median(lp_mean), "max": max(lp_mean)}
        if lp_mean
        else None
    ),
    "reward_mean_20_step_blocks": [
        round(st.mean(reward[i : i + 20]), 4) for i in range(0, len(reward), 20)
    ],
    "reward_mean_step_1": reward[0] if reward else None,
    "rr": {
        "steps_gate_pass": sum(1 for v in col("rollout_corr/rr_gate_pass") if v == 1.0),
        "digests_compared": sum(col("rollout_corr/rlk_digests_compared")),
        "input_mismatch": sum(col("rollout_corr/rlk_input_mismatch")),
        "velocity_mismatch": sum(col("rollout_corr/rlk_velocity_mismatch")),
        "mean_mismatch": sum(col("rollout_corr/rlk_mean_mismatch")),
        "train_digests_compared": sum(col("actor/rollout_corr/rlk_train_digests_compared")),
        "train_velocity_mismatch": sum(col("actor/rollout_corr/rlk_train_velocity_mismatch")),
        "train_mean_mismatch": sum(col("actor/rollout_corr/rlk_train_mean_mismatch")),
    },
    "gpu_peak_mib": peaks,
    "host_used_peak_mib": host_peak,
}
(out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
for k, v in summary.items():
    print(f"{k}: {v}")
