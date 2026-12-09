#!/usr/bin/env python3
"""E3 gates (#879 arm B: 100 Miles steps with the RL-Kernel strict trainer).

usage: e3_gates.py <RUN>   (<RUN> = <WORK>/runs/h6_strict-<TAG>; the Miles run is <RUN>/run)

Writes <RUN>/e3_gates.json and prints one line per gate. Informational numbers (step time,
logprob gap, memory, live checksums) are in the JSON under "info"; they are not gates.
"""
import ast
import glob
import json
import os
import re
import sys

RUN = sys.argv[1]
STEPS = int(os.environ.get("E3_STEPS", "100"))
EXPECT = {  # rl_engine / tests trees of the #1048 head ab5314692 (= this handoff's code)
    "rlk_rl_engine_tree": "89ee345747f3aaf2a46bc0babcf8872918f3e5d1",
    "rlk_tests_tree": "bef248e30ec60795c722fa786a2266602598813e",
}
STEP = re.compile(r" - step (\d+): (\{.*\})")
PERF = re.compile(r"perf (\d+): (\{.*\})")


def lit(text):
    return ast.literal_eval(re.sub(r"-?\b(nan|inf)\b", "None", text))


def read(path):
    return open(path, errors="replace").read() if os.path.exists(path) else ""


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


log = read(os.path.join(RUN, "run", "train.log"))
steps = {int(n): lit(d) for n, d in STEP.findall(log)}
perf = {}
for n, d in PERF.findall(log):
    perf.setdefault(int(n), {}).update(lit(d))
rc = re.findall(r"train rc=(\d+)", log)
nonfinite = sorted({n for n, d in steps.items() for v in d.values() if v is None})
g = {
    "train": {
        "rc": int(rc[-1]) if rc else None,
        "trainer_steps": len(steps),
        "missing_steps": [n for n in range(STEPS) if n not in steps],
        "nonfinite_steps": nonfinite,
    }
}
g["train_ok"] = g["train"]["rc"] == 0 and not g["train"]["missing_steps"] and not nonfinite

env = {}
for line in read(os.path.join(RUN, "strict_launch_env.txt")).splitlines():
    k, _, v = (
        line.partition("=")
        if line.startswith(("RL_KERNEL_", "PYTHONPATH", "TAG"))
        else line.partition(" ")
    )
    env[k] = v
arith = read(os.path.join(RUN, "arith.txt")).strip().partition("=")[2]
g["env"] = {
    k: env.get(k)
    for k in (
        "RL_KERNEL_INKLING2_STRICT",
        "RL_KERNEL_INKLING2_TRAIN_MODE",
        "RL_KERNEL_INKLING2_ARITH",
        "RL_KERNEL_INKLING2_READBACK_DIR",
        "TAG",
        "rlk",
        "rlk_status",
        "rlk_rl_engine_tree",
        "rlk_tests_tree",
        "native",
        "native_status",
        "miles",
    )
}
g["env"]["arith_txt"] = arith
g["env_ok"] = (
    env.get("RL_KERNEL_INKLING2_STRICT") == "1"
    and env.get("RL_KERNEL_INKLING2_TRAIN_MODE") == "strict"
    and bool(arith)
    and env.get("RL_KERNEL_INKLING2_ARITH") == arith
    and bool(env.get("RL_KERNEL_INKLING2_READBACK_DIR"))
    and env.get("rlk_status") == "[]"
    and all(env.get(k) == v for k, v in EXPECT.items())
)

lines = [
    json.loads(x)
    for p in sorted(glob.glob(os.path.join(RUN, "readback", "*.jsonl")))
    for x in open(p)
    if x.strip()
]
per_rank = {}
for x in lines:
    r = per_rank.setdefault(x["rank"], {"forwards": 0, "grad_forwards": 0})
    r["forwards"] += 1
    r["grad_forwards"] += bool(x.get("grad"))
g["readback"] = {
    "forwards": len(lines),
    "ranks": sorted(per_rank),
    "per_rank": {str(k): v for k, v in sorted(per_rank.items())},
    "all_48": bool(lines) and all(x["logical_visits"] == 48 and x["complete"] for x in lines),
    "fallback_free": bool(lines) and all(x["fallback_free"] for x in lines),
    "fallbacks": sorted({f for x in lines for f in x.get("fallbacks", [])}),
    "arith": sorted({str(x.get("arith")) for x in lines}),
    "backends": sorted({json.dumps(x.get("backends"), sort_keys=True) for x in lines}),
    "t_first": min((x["t"] for x in lines), default=None),
    "t_last": max((x["t"] for x in lines), default=None),
}
rb = g["readback"]
g["readback_ok"] = (
    rb["ranks"] == list(range(8))
    and all(v["grad_forwards"] > 0 for v in per_rank.values())
    and rb["all_48"]
    and rb["fallback_free"]
)
g["contract_ok"] = bool(arith) and rb["arith"] == [arith] and len(rb["backends"]) == 1

times = [perf.get(n, {}).get("perf/step_time") for n in range(1, STEPS)]
diff = [steps[n].get("train/train_rollout_logprob_abs_diff") for n in sorted(steps)]
peak = {}
for p in sorted(glob.glob(os.path.join(RUN, "gpu_mem_node*.csv"))):
    mib = [int(m) for m in re.findall(r",\s*(\d+) MiB", read(p))]
    peak[os.path.basename(p)] = max(mib, default=None)
live = {}
for p in sorted(glob.glob(os.path.join(RUN, "live_node*.json"))):
    try:
        entries = json.load(open(p))
        live[os.path.basename(p)] = {
            "entries": len(entries),
            "success": sum(bool(e.get("success")) for e in entries),
        }
    except Exception as e:  # noqa: BLE001 - informational only
        live[os.path.basename(p)] = {"error": repr(e)}
g["info"] = {
    "step_time_mean_1_on": mean(times),
    "step_time_sum": sum(t for t in [perf.get(0, {}).get("perf/step_time")] + times if t),
    "logprob_abs_diff_first10": mean(diff[:10]),
    "logprob_abs_diff_last10": mean(diff[-10:]),
    "peak_mib": peak,
    "live_checksums": live,
    "note": "rollout is native SGLang, so the train/rollout logprob gap is informational"
    " (not 0 by design)",
}
g["all_gates"] = all(g[k] for k in ("train_ok", "env_ok", "readback_ok", "contract_ok"))
json.dump(g, open(os.path.join(RUN, "e3_gates.json"), "w"), indent=1)
for k in ("train_ok", "env_ok", "readback_ok", "contract_ok", "all_gates"):
    print(k, g[k])
