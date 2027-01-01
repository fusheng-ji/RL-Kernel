#!/usr/bin/env python3
"""Recompute the numbers in README.md from the two JSON files next to this script (standard library only)."""
import json, pathlib, statistics as S
R = pathlib.Path(__file__).resolve().parent
e = json.load(open(R / "b200_strictC_100_e2e.json"))["step_metrics"]
p = json.load(open(R / "b200_strictC_100_perf.json"))["samples"]
m = lambda k: S.mean(x[k] for x in p)
G = 2**30
print(len(e), "steps;", sum(x["bit_mismatches"] for x in e), "/", sum(x["selected_tokens"] for x in e), "tokens differ; fallback_free",
      all(x["fallback_free"] for x in e), "; visits", sorted({x["logical_visits"] for x in e}))
print(f"steps {p[0]['step']}-{p[-1]['step']}: step {m('step_seconds'):.1f} s, rollout {m('perf/rollout_time'):.1f}, train {m('perf/train_time'):.1f}, decode {m('decode_ms'):.1f} ms, "
      f"{sum(x['generated_tokens'] for x in p) / sum(x['step_seconds'] for x in p):.0f} tok/s")
pk = [x["peak_memory_bytes"] / G for x in p]
print(f"peak {max(pk):.1f} GiB at step {p[pk.index(max(pk))]['step']}, median of per-step peaks {S.median(pk):.1f} GiB; reward, last 10 steps {S.mean(x['reward'] for x in e[90:]):.3f}")

n = R.parents[2] / "pr879/inkling2-miles-ab/b200-strict/b200_native_100_perf.json"  # native run of PR 879, same branch
if n.exists():
    q = json.load(open(n))["samples"]; d = lambda k: S.mean(x[k] for x in q)
    print(f"native: step {d('step_seconds'):.1f} s, rollout {d('perf/rollout_time'):.1f}, train {d('perf/train_time'):.1f}; strict / native step {m('step_seconds') / d('step_seconds'):.2f}x")
