"""Verdict of a row 29 H100 stage: ``check.py m0|l0 <run> --reference <b200-reference.json>``.

m0: the fetch exited 0. l0 (each ``GATE`` line prints PASS or FAIL): the unit tests pass; both gate
repeats exit 0 and pass every gated check; the GPU is compute capability 9.0; every check the B200
reference has is present (the two released-index checks only in ``index`` mode); the CUDA Graph sync
checks are among them; the repeats agree on every verdict and on the reported merge error. The merge
error (adapter folded into W and re-rounded to BF16, against the unmerged result) and the gate time
are NOTE lines, never gated. Exit code 0 whatever the verdict: the verdict is the printed text.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

INDEX_ONLY = {"mini.targets_equal_released_index_kinds", "fail_closed.not_a_checkpoint_key"}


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

    rcs = (a.run / "rc.txt").read_text() if (a.run / "rc.txt").exists() else ""
    if a.stage == "m0":
        gate("fetch_rc0", "fetch rc=0" in rcs)
        print(f"STAGE m0 {'PASS' if ok else 'FAIL'}")
        return 0
    ref = json.loads(a.reference.read_text())
    mode = (a.run / "mode.txt").read_text().strip() if (a.run / "mode.txt").exists() else "?"
    print(f"NOTE mode {mode} (index = target set compared with the released index)")
    gate("pytest_rc0", "pytest rc=0" in rcs)
    log = (a.run / "pytest.log").read_text() if (a.run / "pytest.log").exists() else ""
    m = re.search(r"(\d+) passed", log)
    gate(
        "pytest_count", bool(m) and int(m.group(1)) >= ref["pytest_passed"], m.group(0) if m else ""
    )
    reps = []
    for rep in (0, 1):
        p = a.run / f"row29-rep{rep}.json"
        reps.append(json.loads(p.read_text()) if p.exists() else None)
    need = set(ref["gated_check_names"]) - (INDEX_ONLY if mode != "index" else set())
    for rep, r in enumerate(reps):
        gate(f"rep{rep}.report_exists", r is not None)
        if r is None:
            continue
        gate(f"rep{rep}.rc0", f"row29-rep{rep} rc=0" in rcs)
        gate(f"rep{rep}.gated_pass", r["pass"], f"{r['gated_pass']}/{r['gated']}")
        gate(f"rep{rep}.sm90", r["capability"] == [9, 0], r["device"])
        names = {c["name"] for c in r["checks"]}
        gate(
            f"rep{rep}.has_all_reference_checks",
            need <= names,
            f"missing {sorted(need - names)[:3]}",
        )
        graph = [c for c in r["checks"] if "graph" in c["name"] and c["gated"]]
        gate(
            f"rep{rep}.cuda_graph_sync_checks",
            bool(graph) and all(c["pass"] for c in graph),
            f"{len(graph)}",
        )
    if all(reps):
        v0 = {c["name"]: c["pass"] for c in reps[0]["checks"]}
        v1 = {c["name"]: c["pass"] for c in reps[1]["checks"]}
        gate("repeats.same_verdicts", v0 == v1)
        rep_keys = ("worst_fraction_of_outputs_differing", "worst_max_abs")
        m0 = {c["name"]: [c.get(k) for k in rep_keys] for c in reps[0]["checks"] if not c["gated"]}
        m1 = {c["name"]: [c.get(k) for k in rep_keys] for c in reps[1]["checks"] if not c["gated"]}
        gate("repeats.same_reported_numbers", m0 == m1)
        for name, vals in m0.items():
            print(f"NOTE {name}: outputs differing {vals[0]}, max abs {vals[1]}")
        print(f"NOTE gate seconds: {reps[0]['seconds']}, {reps[1]['seconds']}")
    print(f"STAGE l0 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
