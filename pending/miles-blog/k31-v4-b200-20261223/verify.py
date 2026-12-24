#!/usr/bin/env python3
"""Recompute the numbers in README.md from the files next to this script (standard library only)."""
import gzip, json, pathlib, statistics
R = pathlib.Path(__file__).resolve().parent
P = {}
for c in ("93l/native", "93l/strict-v4", "4l/native", "4l/strict-v4"):
    bad = n = past = 0; rolls = set()
    for l in gzip.open(R / c / "logp-bits.jsonl.gz", "rt"):
        s = json.loads(l); a, b, m = s["rollout_logp_bits"], s["trainer_logp_bits"], s["loss_mask"]
        assert len(a) == len(b) == len(m); rolls.add(s["rollout_id"])
        for i, (x, y, k) in enumerate(zip(a, b, m)):
            if k: n += 1; bad += x != y; past += s["prompt_len"] + i > 2048
    print(f"{c}: {bad:,} / {n:,} tokens differ over {len(rolls)} rollouts; {past:,} past position 2,048")
    P[c] = json.load(open(R / c / "perf-steps.json"))[1:]
for d in ("4l", "93l"):
    m = lambda arm, k: statistics.median(x[k] for x in P[f"{d}/{arm}"])
    print(d, f"{len(P[d + '/native'])} step(s) after the first:", "; ".join(f"{k[:-2]} {m('strict-v4', k):,.1f} / {m('native', k):,.1f} s = {m('strict-v4', k) / m('native', k):.2f}x" for k in ("step_s", "rollout_s", "train_s", "logprob_s")))
