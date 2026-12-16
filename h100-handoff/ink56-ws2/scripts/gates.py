#!/usr/bin/env python3
"""Collect a WS2 stage directory (W1 / W2 / W3) into gates.json and print the gates.

usage: gates.py <run dir>
"""

import ast
import csv
import glob
import json
import os
import re
import statistics
import sys
from datetime import datetime

PERF = re.compile(r"perf (\d+): (\{.*\})")


def jsonl(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        out += [json.loads(line) for line in open(path) if line.strip()]
    return out


def perf_lines(train_log):
    steps = {}
    for line in open(train_log, errors="replace"):
        match = PERF.search(line)
        if match:
            try:
                steps[int(match.group(1))] = ast.literal_eval(match.group(2))
            except (ValueError, SyntaxError):
                pass
    return [steps[k] for k in sorted(steps)]


def peak_mem_gib(arm_dir, run_dir):
    """Peak per-GPU memory.used in the arm (own csv on one node, else node csvs in its window)."""
    launch = open(os.path.join(arm_dir, "launch_env.txt")).read()
    start = re.search(r"start=(\d+)", launch)
    end = re.search(r"end=(\d+)", launch)
    files = glob.glob(os.path.join(arm_dir, "gpu_mem.csv")) or glob.glob(
        os.path.join(run_dir, "gpu_mem_node*.csv")
    )
    peak = 0.0
    for path in files:
        for row in csv.reader(open(path, errors="replace")):
            if len(row) < 3:
                continue
            try:
                stamp = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                used = float(row[2].strip().split()[0]) / 1024
            except ValueError:
                continue
            if start and end and not int(start.group(1)) <= stamp <= int(end.group(1)):
                continue
            peak = max(peak, used)
    return round(peak, 1)


def arm_summary(run_dir, arm):
    d = os.path.join(run_dir, arm)
    log = os.path.join(d, "train.log")
    if not os.path.exists(log):
        return None
    text = open(log, errors="replace").read()
    rc = re.findall(r"train rc=(\d+)", text)
    perf = perf_lines(log)
    actor = [p.get("perf/actor_train_time") for p in perf if "perf/actor_train_time" in p]
    step = [p.get("perf/step_time") for p in perf if "perf/step_time" in p]
    digests = jsonl(os.path.join(d, "digests", "rank*.jsonl"))
    installs = jsonl(os.path.join(d, "digests", "install-rank*.jsonl"))
    counters = jsonl(os.path.join(d, "digests", "counters-rank*.jsonl"))
    sync = jsonl(os.path.join(d, "digests", "weight-sync-rank*.jsonl"))
    summary = {
        "rc": int(rc[-1]) if rc else None,
        "steps": len(perf),
        "actor_train_time": [round(x, 1) for x in actor],
        "step_time": [round(x, 1) for x in step],
        "peak_mem_gib": (
            peak_mem_gib(d, run_dir) if os.path.exists(os.path.join(d, "launch_env.txt")) else None
        ),
        "digest_ranks": len({x["rank"] for x in digests}),
        "digest_seconds_mean": (
            round(statistics.mean(x["seconds"] for x in digests), 2) if digests else None
        ),
        "installed": None,
    }
    if installs:
        first = installs[0].get("deterministic", {})
        summary["installed"] = {
            "ranks": len(installs),
            "pieces": first.get("pieces"),
            "dispatch": first.get("dispatch"),
            "rs_modules": first.get("reduce_scatter", {}).get("modules"),
            "rs_paths": sorted(
                {
                    p
                    for i in installs
                    for p in i.get("deterministic", {}).get("reduce_scatter", {}).get("paths", [])
                }
            ),
            "shared_grad": first.get("shared_grad"),
        }
    if counters:
        last = {}
        for line in counters:
            last[line.get("rank", len(last))] = line
        lines = list(last.values())
        summary["counters"] = {
            "rs_calls": sum(
                sum(x.get("reduce_scatter", {}).get("calls", {}).values()) for x in lines
            ),
            "folds": sum(f["folds"] for x in lines for f in x.get("shared_grad_live", [])),
            "unflushed": sum(f["unflushed"] for x in lines for f in x.get("shared_grad_live", [])),
            "peak_held_gib": round(
                max(
                    (f["peak_held_bytes"] for x in lines for f in x.get("shared_grad_live", [])),
                    default=0,
                )
                / 2**30,
                2,
            ),
        }
    if sync:
        summary["weight_sync"] = {
            "lines": len(sync),
            "ranks": len({x["rank"] for x in sync}),
            "versions": sorted({x["version"] for x in sync}),
            "all_ok": all(x["ok"] for x in sync),
            "matched_per_check": sorted({x.get("matched") for x in sync}),
            "n_engine_only": sorted({x.get("n_engine_only") for x in sync}),
            "skipped_by_engine": sorted({x.get("skipped_by_engine") for x in sync}),
            "digests_per_version": {
                v: sorted({x["digest"] for x in sync if x["version"] == v and x["digest"]})
                for v in sorted({x["version"] for x in sync})
            },
            "hash_seconds_mean": round(statistics.mean(x["hash_seconds"] for x in sync), 2),
            "readback_seconds_mean": round(statistics.mean(x["readback_seconds"] for x in sync), 2),
            "errors": [x.get("error", "")[:300] for x in sync if not x["ok"]][:3],
        }
    grad_sample = os.path.join(d, "digests", "rank0-grad-step1.pt")
    if os.path.exists(grad_sample):
        import torch

        values = [v for v in torch.load(grad_sample).values() if v.numel()]
        # a uniform-reward GRPO group has zero advantage: an all-zero gradient makes
        # a reproducibility comparison vacuous
        summary["grad_sample_max_abs"] = max((v.abs().max().item() for v in values), default=0.0)
        summary["grad_nonzero_tensors"] = sum(int(v.abs().max().item() > 0) for v in values)
    readback = jsonl(os.path.join(d, "readback", "*.jsonl"))
    if readback:
        summary["strict_readback"] = {
            "lines": len(readback),
            "visits": sorted({x.get("logical_visits") for x in readback}),
            "fallback_free": all(x.get("fallback_free") for x in readback),
        }
    return summary


def main(run_dir):
    gates = {"run": os.path.basename(run_dir.rstrip("/")), "arms": {}, "cmp": {}, "tp": {}}
    for arm in sorted(os.listdir(run_dir)):
        s = arm_summary(run_dir, arm) if os.path.isdir(os.path.join(run_dir, arm)) else None
        if s is not None:
            gates["arms"][arm] = s
    for path in sorted(glob.glob(os.path.join(run_dir, "cmp_*.json"))):
        c = json.load(open(path))
        gates["cmp"][os.path.basename(path)[4:-5]] = {
            "bitwise_equal": c["bitwise_equal"],
            "differing": [
                (s["step"], s["kind"], s["differing"], s["tensors"], s["sample_max_abs_diff"])
                for s in c["steps"]
            ],
        }
    for path in sorted(glob.glob(os.path.join(run_dir, "tp[0-9].json"))):
        t = json.load(open(path))
        gates["tp"][os.path.basename(path)[:-5]] = {
            "all_ok": t["all_ok"],
            "ranks": t["ranks"],
            "status": t["qualify_tp_ep"]["status"],
            "matched": [r["matched"] for r in t["per_rank"]],
            "mismatched": [r["mismatched"][:5] for r in t["per_rank"]],
            "timings": t["timings"],
        }
    arms, cmp = gates["arms"], gates["cmp"]
    g = {}
    if "s1a_s1b" in cmp:
        g["repro_strict_hooks_on"] = cmp["s1a_s1b"]["bitwise_equal"] and all(
            arms.get(a, {}).get("rc") == 0
            and arms[a]["steps"] >= 2
            and arms[a].get("grad_sample_max_abs", 0.0) > 0
            for a in ("s1a", "s1b")
        )
    if "n1a_n1b" in cmp:
        g["info_repro_native_hooks_on"] = cmp["n1a_n1b"]["bitwise_equal"]
    for name in ("n0a_n0b", "s0a_s0b"):
        if name in cmp:
            g[f"info_repro_{name}"] = cmp[name]["bitwise_equal"]
    hooked = [a for a, s in arms.items() if (s.get("installed") or {}).get("pieces")]
    if hooked:
        g["hooks_installed"] = all(
            arms[a]["installed"]["ranks"] == arms[a]["digest_ranks"]
            and arms[a].get("counters", {}).get("rs_calls", 0) > 0
            and arms[a].get("counters", {}).get("folds", 0) > 0
            and arms[a].get("counters", {}).get("unflushed", 1) == 0
            for a in hooked
        )
    if "sync" in arms and arms["sync"].get("weight_sync"):
        ws = arms["sync"]["weight_sync"]
        g["weight_sync_every_update"] = (
            arms["sync"]["rc"] == 0 and ws["all_ok"] and len(ws["versions"]) >= 2
        )
    for tp in ("tp2", "tp4"):
        if tp in gates["tp"]:
            g[f"{tp}_readback_qualified"] = (
                gates["tp"][tp]["all_ok"] and gates["tp"][tp]["status"] == "qualified"
            )
    gates["gates"] = g
    with open(os.path.join(run_dir, "gates.json"), "w") as f:
        json.dump(gates, f, indent=1)
    for arm, s in arms.items():
        print(
            arm,
            json.dumps(
                {
                    k: s.get(k)
                    for k in (
                        "rc",
                        "steps",
                        "actor_train_time",
                        "peak_mem_gib",
                        "grad_sample_max_abs",
                        "digest_seconds_mean",
                        "counters",
                        "weight_sync",
                    )
                },
                default=str,
            ),
        )
    for name, c in cmp.items():
        print("cmp", name, json.dumps(c))
    for name, t in gates["tp"].items():
        print(name, json.dumps(t))
    print("gates", json.dumps(g))


if __name__ == "__main__":
    main(sys.argv[1])
