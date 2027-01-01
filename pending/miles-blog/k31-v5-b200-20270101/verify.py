#!/usr/bin/env python3
"""Recompute the numbers in README.md from the files next to this script (needs numpy)."""
import json, pathlib, statistics as st
import numpy as np
R = pathlib.Path(__file__).resolve().parent
S = {}
for run in ("native-a", "native-b", "strict"):
    n = bad = past = 0; gaps = []
    for f in sorted((R / run).glob("rollout*.npz")):
        z = np.load(f); a, b = z["rollout_logp_bits"], z["trainer_logp_bits"]; L, P = z["response_len"], z["prompt_len"]
        assert a.dtype == b.dtype == np.uint32 and len(a) == len(b) == L.sum() and len(np.unique(z["sample_index"])) == len(L) == 512
        pos = np.arange(len(a)) - np.repeat(np.cumsum(L) - L, L) + np.repeat(P, L)  # position of each sampled token in its request
        x, y = a.view(np.float32), b.view(np.float32); assert np.isfinite(x).all() and np.isfinite(y).all()
        n += len(a); bad += int((a != b).sum()); past += int((pos > 2048).sum()); gaps.append(float(np.abs(x.astype(np.float64) - y).mean()))
    print(f"{run}: {bad:,} / {n:,} tokens differ over {len(gaps)} rollouts; mean gap {min(gaps):.4f} to {max(gaps):.4f}; {past:,} past position 2,048")
    S[run] = json.load(open(R / run / "steps.json"))
def times(run, k):
    d = S[run]
    if k == "whole step": return [d["step_raw"][i] - (d["save"] or [0] * 9)[i] for i in (1, 2)]
    return d["phases"][k][1:4]
for k in ("whole step", "rollout", "train", "log_probs", "actor_train", "update_weights"):
    s, t = st.median(times("strict", k)), st.median(times("native-a", k) + times("native-b", k))
    print(f"{k}: {s:,.1f} / {t:,.1f} s = {s / t:.2f}x")
