# SPDX-License-Identifier: Apache-2.0
"""T27 summary: #1176 base vs head native output digests per venv, and the tests.

    python -I compare.py <OUT>
"""

import json
import os
import re
import sys

out = sys.argv[1]
summary: dict = {"gates": {}}


def load(name):
    path = os.path.join(out, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    with open(path) as f:
        return json.load(f)


def outputs(report):
    native = (report or {}).get("archs", {}).get("native", {})
    return {
        name: e.get("output_sha256") or "error: " + e.get("error", "?")
        for name, e in native.items()
    }


for venv in ("V", "VO"):
    imp = {side: load(f"import-{venv}-{side}.json") or {} for side in ("base", "head")}
    base, head = outputs(load(f"exec-{venv}-base.json")), outputs(load(f"exec-{venv}-head.json"))
    errors = sorted(
        f"{side}/{n}"
        for side, o in (("base", base), ("head", head))
        for n, v in o.items()
        if v.startswith("error")
    )
    differ = sorted(n for n in set(base) | set(head) if base.get(n) != head.get(n))
    summary[venv] = {
        "torch": imp["head"].get("torch"),
        "triton": imp["head"].get("triton"),
        "capability": imp["head"].get("capability"),
        "entries": len(head),
        "errors": errors,
        "outputs_differ": differ,
    }
    summary["gates"][f"a_{venv}_sm90"] = all((imp[s].get("capability") or [0])[0] == 9 for s in imp)
    summary["gates"][f"a_{venv}_checkouts_used"] = all(imp[s].get("rl_engine") is True for s in imp)
    summary["gates"][f"a_{venv}_no_entry_error"] = len(head) > 0 and not errors
    summary["gates"][f"a_{venv}_base_equals_head"] = len(head) > 0 and not differ


def pytest_line(name):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        return None, None
    text = open(path).read()
    rc = re.search(r"exit=(\d+)", text)
    tail = [ln for ln in text.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    return (int(rc.group(1)) if rc else None), (tail[-1].strip() if tail else None)


def failed(name):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        return None
    lines = open(path).read().splitlines()
    return sorted(
        ln.split(" - ")[0].split(" ", 1)[1] for ln in lines if ln.startswith(("FAILED ", "ERROR "))
    )


for venv in ("V", "VO"):
    base_f, head_f = failed(f"tests-{venv}-base.log"), failed(f"tests-{venv}-head.log")
    fp_f = [f for f in head_f or [] if "test_triton_lowering_fingerprint.py" in f]
    gemm_f = [f for f in head_f or [] if f not in fp_f]
    summary[f"tests-{venv}"] = {
        "base": pytest_line(f"tests-{venv}-base.txt")[1],
        "head": pytest_line(f"tests-{venv}-head.txt")[1],
        "gemm_failed_at_base": None if base_f is None else len(base_f),
        "gemm_failed_at_head": len(gemm_f),
        "fingerprint_failed": fp_f,
        "new_at_head": sorted(set(gemm_f) - set(base_f or [])),
    }
    summary["gates"][f"tests_{venv}_fingerprint_pass"] = head_f is not None and not fp_f
    summary["gates"][f"tests_{venv}_gemm_no_new_failure"] = base_f is not None and gemm_f == base_f

# reported, not gated: the head in the two venvs (output bytes, then the FP sequences behind them)
v_out, vo_out = outputs(load("exec-V-head.json")), outputs(load("exec-VO-head.json"))
summary["V_vs_VO_outputs"] = {
    "equal": sorted(n for n in v_out if v_out[n] == vo_out.get(n)),
    "differ": sorted(n for n in set(v_out) | set(vo_out) if v_out.get(n) != vo_out.get(n)),
}
for kind in ("exec", "compile"):
    d = load(f"diff-{kind}-V-VO.json")
    if d is not None:
        summary[f"V_vs_VO_{kind}"] = {
            "equal": len(d["equal"]),
            "fp_sequence_equal_ptx_differs": len(d["fp_sequence_equal_ptx_differs"]),
            "differ": sorted(d["differ"]),
        }
summary["ok"] = all(summary["gates"].values())
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
for k, v in summary.items():
    print(f"{k}: {v}")
