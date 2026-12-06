"""G6 per-step timings: median and range of steps 2-8 and the gate fields, from train.log or gate-lines.txt.
usage: g6_steps.py <run folder> [...]"""
import re, sys, statistics as st, json
from pathlib import Path
def _f(v):
    try: float(v); return True
    except ValueError: return False
for run in sys.argv[1:]:
    src = Path(run) / "train.log"
    if not src.exists():
        src = Path(run) / "gate-lines.txt"  # the uploaded folders keep the step lines only
    log = src.read_text(errors="replace")
    steps = {}
    for line in log.splitlines():
        m = re.search(r"\bstep:(\d+) ", line)
        if not m or "timing_s/step:" not in line: continue
        vals = dict(re.findall(r"(\S+?):(-?[0-9.eE+-]+|nan|inf)(?=\s|$)", line[m.start():]))
        steps[int(m.group(1))] = {k: float(v) for k, v in vals.items() if _f(v)}
    s2 = [s for s in sorted(steps) if s >= 2]
    ph = ["step", "gen", "old_log_prob", "update_actor", "update_weights"]
    med = {p: round(st.median(steps[s][f"timing_s/{p}"] for s in s2), 1) for p in ph} if s2 else {}
    rng = (min(steps[s]["timing_s/step"] for s in s2), max(steps[s]["timing_s/step"] for s in s2)) if s2 else None
    keys = ["rollout_corr/rlk_velocity_mismatch", "rollout_corr/rlk_mean_mismatch", "rollout_corr/rlk_digests_compared",
            "actor/rollout_corr/rlk_train_velocity_mismatch", "actor/rollout_corr/rlk_train_mean_mismatch",
            "rollout_corr/logprob_abs_diff_max"]
    gate = all(steps[s].get(keys[0]) == 0 and steps[s].get(keys[1]) == 0 and steps[s].get(keys[2], 0) > 0
               and steps[s].get(keys[3]) == 0 and steps[s].get(keys[4]) == 0 and steps[s].get(keys[5]) == 0 for s in steps)
    cmp = sorted({steps[s].get(keys[2]) for s in steps}); tr = sorted({steps[s].get('actor/rollout_corr/rlk_train_digests_compared') for s in steps})
    print(run.split('/')[-1], "steps", sorted(steps), "median", med, "range", rng, "gate", gate, "compared", cmp, "train_compared", tr)
