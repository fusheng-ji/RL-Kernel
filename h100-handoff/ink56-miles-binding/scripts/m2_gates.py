#!/usr/bin/env python3
"""M2 gates from the run directory (arg: $RUN). Prints one line per gate and writes gates.json."""
import ast
import glob
import json
import math
import os
import re
import sys

RUN = sys.argv[1]
STEP = re.compile(r" - step (\d+): (\{.*\})")


def train(sub):
    path = os.path.join(RUN, sub, "train.log")
    if not os.path.exists(path):
        return {"rc": None}
    text = open(path, errors="replace").read()
    rc = re.findall(r"train rc=(\d+)", text)
    steps = [ast.literal_eval(re.sub(r"\b(nan|inf)\b", "None", m[1])) for m in STEP.findall(text)]
    loss = steps[-1].get("train/loss") if steps else None
    return {
        "rc": int(rc[-1]) if rc else None,
        "trainer_steps": len(steps),
        "loss": loss,
        "loss_finite": isinstance(loss, float) and math.isfinite(loss),
    }


def readback(sub):
    lines = [
        json.loads(x)
        for p in glob.glob(os.path.join(RUN, sub, "readback", "*.jsonl"))
        for x in open(p)
        if x.strip()
    ]
    ranks = sorted({x["rank"] for x in lines})
    return {
        "forwards": len(lines),
        "ranks": ranks,
        "all_48": bool(lines) and all(x["logical_visits"] == 48 and x["complete"] for x in lines),
        "fallback_free": bool(lines) and all(x["fallback_free"] for x in lines),
        "fallbacks": sorted({f for x in lines for f in x.get("fallbacks", [])}),
    }


def cmp(name):
    path = os.path.join(RUN, name)
    return json.load(open(path)) if os.path.exists(path) else None


g = {}
c = cmp("cmp_native_pass.json")
g["pass_bitwise_equal_native"] = (
    bool(c)
    and c["common"] > 0
    and all(
        c["fields"][k]["bit"] == 0 for k in ("old_log_probs", "train_log_probs") if k in c["fields"]
    )
)
for sub in ("native", "pass", "native16", "bound16", "bound_real"):
    g[f"{sub}_train"] = train(sub)
for sub in ("bound16", "bound_real"):
    rb = readback(sub)
    g[f"{sub}_readback"] = rb
    g[f"{sub}_ok"] = (
        g[f"{sub}_train"]["rc"] == 0
        and g[f"{sub}_train"]["trainer_steps"] >= 1
        and g[f"{sub}_train"]["loss_finite"]
        and rb["all_48"]
        and rb["fallback_free"]
        and rb["ranks"] == list(range(8))
    )
c16 = cmp("cmp_native16_bound16.json")
g["bound16_finite"] = bool(c16) and all(
    v["nan_b"] == 0 for k, v in c16["fields"].items() if k in ("old_log_probs", "train_log_probs")
)
g["native16_vs_bound16"] = c16 and {
    k: {x: v[x] for x in ("tokens", "bit", "mean_abs", "max_abs")} for k, v in c16["fields"].items()
}
ARITH = os.environ.get("ARITH", "v2")
lines = [
    json.loads(x)
    for sub in ("bound16", "bound_real")
    for p in glob.glob(os.path.join(RUN, sub, "readback", "*.jsonl"))
    for x in open(p)
    if x.strip()
]
par = cmp("parity_bound16.json")
g["contract"] = {
    "expected_arith": ARITH,
    "readback_arith": sorted({str(x.get("arith")) for x in lines}),
    "parity_contract": par and par.get("contract"),
}
g["contract_ok"] = (
    bool(lines)
    and g["contract"]["readback_arith"] == [ARITH]
    and bool(par)
    and (par.get("contract") or {}).get("arith") == ARITH
    and not (par.get("contract") or {}).get("overrides")
)
g["parity_bitwise"] = (
    bool(par) and par["total"]["tokens"] > 0 and par["total"]["bit_mismatches"] == 0
)
g["parity_total"] = par and par["total"]
g["all_gates"] = all(
    g[k]
    for k in (
        "pass_bitwise_equal_native",
        "bound16_ok",
        "bound_real_ok",
        "bound16_finite",
        "parity_bitwise",
        "contract_ok",
    )
)
json.dump(g, open(os.path.join(RUN, "gates.json"), "w"), indent=1)
for k in (
    "pass_bitwise_equal_native",
    "bound16_ok",
    "bound_real_ok",
    "bound16_finite",
    "parity_bitwise",
    "contract_ok",
    "all_gates",
):
    print(k, g[k])
