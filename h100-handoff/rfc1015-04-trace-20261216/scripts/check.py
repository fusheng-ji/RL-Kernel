"""Verdict of a row 04 H100 stage: ``check.py g0 <run> --reference <b200-reference.json>``.

g0 (each ``GATE`` line prints PASS or FAIL): the `_C` build exits 0 and the extension in the checkout has
``vidu_router_topk``; the unit tests pass; both gate repeats exit 0, run on compute capability 9.0, pass
every gated check, have every check name of the B200 reference, and agree on every verdict and on every
trace digest. Whether the H100 trace digests equal the B200 ones, the build time and the gate seconds are
NOTE lines, never gated. Exit code 0 whatever the verdict: the verdict is the printed text.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    a = ap.parse_args()
    ok = True

    def gate(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"GATE {name} {'PASS' if cond else 'FAIL'} {extra}".rstrip())

    ref = json.loads(a.reference.read_text())
    rcs = (a.run / "rc.txt").read_text() if (a.run / "rc.txt").exists() else ""
    env = (a.run / "env.txt").read_text() if (a.run / "env.txt").exists() else ""
    gate("build_rc0", "build rc=0" in rcs)
    gate("extension_in_tree_with_router_topk", "in_tree True" in env and "router_topk True" in env)
    gate("pytest_rc0", "pytest rc=0" in rcs)
    log = (a.run / "pytest.log").read_text() if (a.run / "pytest.log").exists() else ""
    m = re.search(r"(\d+) passed", log)
    gate(
        "pytest_count", bool(m) and int(m.group(1)) >= ref["pytest_passed"], m.group(0) if m else ""
    )
    reps = []
    for rep in (0, 1):
        p = a.run / f"row04-rep{rep}.json"
        reps.append(json.loads(p.read_text()) if p.exists() else None)
    need = set(ref["gated_check_names"])
    for rep, r in enumerate(reps):
        gate(f"rep{rep}.report_exists", r is not None)
        if r is None:
            continue
        gate(f"rep{rep}.rc0", f"row04-rep{rep} rc=0" in rcs)
        gate(f"rep{rep}.sm90", r["capability"] == [9, 0], r["device"])
        gate(f"rep{rep}.gated_pass", r["pass"], f"{r['gated_pass']}/{r['gated']}")
        names = {c["name"] for c in r["checks"]}
        gate(
            f"rep{rep}.has_all_reference_checks",
            need <= names,
            f"missing {sorted(need - names)[:3]}",
        )
    if all(reps):
        v0 = {c["name"]: c["pass"] for c in reps[0]["checks"]}
        v1 = {c["name"]: c["pass"] for c in reps[1]["checks"]}
        gate("repeats.same_verdicts", v0 == v1)
        d0 = {c["name"]: c.get("digest") for c in reps[0]["checks"] if "digest" in c}
        d1 = {c["name"]: c.get("digest") for c in reps[1]["checks"] if "digest" in c}
        gate("repeats.same_trace_digests", bool(d0) and d0 == d1, f"{len(d0)} digests")
        same = sum(ref["trace_digests"].get(k) == v for k, v in d0.items())
        print(f"NOTE trace digests equal to the B200 reference: {same}/{len(d0)}")
        print(f"NOTE gate seconds: {reps[0]['seconds']}, {reps[1]['seconds']}")
    t = re.search(r"build rc=\d+ seconds=(\d+)", rcs)
    if t:
        print(f"NOTE build seconds: {t.group(1)}")
    print(f"STAGE {a.stage} {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
