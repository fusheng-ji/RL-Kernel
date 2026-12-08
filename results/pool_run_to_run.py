#!/usr/bin/env python3
"""Pooled stock-rollout run-to-run |delta logprob| (common prefix), as used in GATE-NOTE.md.

report.json has no pooled value for rollout_repeat, so we pool the per-group
`rollout_repeat.common_prefix` means weighted by their token counts:
    pooled = sum_g(tokens_g * mean_g) / sum_g(tokens_g)
Usage: python3 pool_run_to_run.py C/gap/report.json
"""
import json, sys

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "C/gap/report.json"))
for w, v in r["workloads"].items():
    t = s = 0
    for g, gv in v["groups"].items():
        rr = gv["rollout_repeat"]
        cp = rr["common_prefix"]
        t += cp["tokens"]
        s += cp["tokens"] * cp["abs_delta"]["mean"]
        print(f"{w}\t{g}\tsequences={rr['sequences']}\tidentical={rr['identical_token_sequences']}"
              f"\tcommon_prefix_tokens={cp['tokens']}\tmean={cp['abs_delta']['mean']:.6f}")
    print(f"{w}\tPOOLED\ttokens={t}\tmean={s / t:.6f}")
