# SPDX-License-Identifier: Apache-2.0
"""Gates of one row 55 H100 cell; writes <run>/gates.json and <run>/summary.txt.

    python3 gates.py <run> <loss: recipe|policy> <steps>

summary.txt ends with K31_55_CELL_PASS when G1-G5 hold, else K31_55_CELL_FAIL. The strict / native
ratios and the decode throughput are reported, never gated.
"""

from __future__ import annotations

import json
import os
import re
import statistics as st
import sys

run, loss, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
post, cell = os.path.join(run, "post"), os.path.join(run, "cell")


def load(path: str):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def rows(arm: str) -> list[dict]:
    p = os.path.join(post, f"{arm}-perf.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def rc(path: str) -> int | None:
    try:
        return int(open(path).read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


g: dict = {}
arms = {
    a: {"rc": rc(os.path.join(run, a, "rc")), "steps": len(rows(a))} for a in ("native", "strict")
}
g["G1_arms_complete"] = all(v["rc"] == 0 and v["steps"] == steps for v in arms.values())
env = load(os.path.join(run, "env.json")) or {}
want_cc = [int(x) for x in os.environ.get("EXPECT_CC", "9.0").split(".")]
g["G2_build_sm90"] = env.get("capability") == want_cc and str(env.get("c_file", "")).startswith(
    os.path.join(run, "src") + os.sep
)
comp = load(os.path.join(post, "comparison.json")) or {}
comp_rc = rc(os.path.join(post, "comparison.rc"))
if loss == "recipe":
    g["G3_992"] = comp_rc == 0 and comp.get("schema") == "kimi-k31.comparison-check.v1"
    g["G4_994"] = rc(os.path.join(post, "perf_report.rc")) == 0 and os.path.exists(
        os.path.join(cell, "performance.json")
    )
else:
    g["G3_992"] = (
        comp_rc == 2
        and comp.get("schema") == "kimi-k31.comparison-conditions-only.v1"
        and bool((comp.get("strict_provenance") or {}).get("accepted"))
    )
    g["G4_994"] = None  # #994 reads comparison checks only; a loss-substituted cell has none
g["G5_995_probe"] = rc(os.path.join(post, "bundle-probe.rc")) == 0
passed = all(v for v in g.values() if v is not None)

# reported, not gated
report: dict = {
    "arms": arms,
    "checker_mode": comp.get("checker_mode"),
    "reason": comp.get("reason"),
}
med = {}
for a in ("native", "strict"):
    r = rows(a)[1:]  # step 0 excluded (warmup), as on B200
    if r:
        med[a] = {k: st.median(x[k] for x in r) for k in ("step_s", "rollout_s", "train_s")}
        med[a]["peak_hbm_gib"] = max(max(x["peak_hbm_bytes_by_rank"]) for x in r) / 2**30
pat = re.compile(
    r"TP0\] Decode batch, #running-req: (\d+),.*cuda graph: (\w+), "
    r"gen throughput \(token/s\): ([\d.]+)"
)
for a in ("native", "strict"):
    try:
        found = [pat.search(x) for x in open(os.path.join(run, a, "runtime.log"), errors="replace")]
    except OSError:
        continue
    tok = [float(m[3]) for m in found if m and int(m[1]) == 16 and float(m[3]) > 0]
    med.setdefault(a, {})["decode_tok_s_at_16"] = st.median(tok) if tok else None
    med[a]["cuda_graph"] = sorted({m[2] for m in found if m})
report["medians"] = med
if "native" in med and "strict" in med and "step_s" in med["native"] and "step_s" in med["strict"]:
    report["strict_over_native"] = {
        k: med["strict"][k] / med["native"][k] for k in ("step_s", "rollout_s", "train_s")
    }
    report["hbm_diff_gib"] = med["strict"]["peak_hbm_gib"] - med["native"]["peak_hbm_gib"]
out = {"gates": g, "pass": passed, "report": report}
json.dump(out, open(os.path.join(run, "gates.json"), "w"), indent=1, sort_keys=True)
lines = [f"{k}: {v}" for k, v in g.items()]
lines.append(
    "report: " + json.dumps(report.get("strict_over_native")) + f" hbm {report.get('hbm_diff_gib')}"
)
lines.append("K31_55_CELL_PASS" if passed else "K31_55_CELL_FAIL")
open(os.path.join(run, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if passed else 1)
