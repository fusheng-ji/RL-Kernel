"""Verdict for one stage of the RFC #1015 (Vidu S3) rows 30 / 37 H100 handoff.

    python check.py r30|r37 <run dir> --reference <b200-reference.json>

Prints one line per gate and a final ``STAGE <s> PASS|FAIL``. Coverage (test counts, digest keys,
cells) and the byte / collective-call accounting of row 37 are compared with the B200 reference;
a different number is a FINDING (an arm skipped or added), not a pass. Digests and drift are never
compared with B200: H100 bits are their own qualification. Row 30 placement-invariance results
(which SDPA path is byte-invariant) are measurements: shown next to B200, never gated.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def rc_ok(run: Path, name: str) -> bool:
    return f"{name} rc=0" in read(run / "rc.txt")


def pytest_line(run: Path, ref: dict[str, Any]) -> tuple[bool, str]:
    log = read(run / "pytest.log")
    m = re.search(r"(\d+) passed", log)
    failed = re.search(r"(\d+) (failed|error)", log)
    ok = rc_ok(run, "pytest") and not failed and m is not None
    n = int(m.group(1)) if m else 0
    sk = re.search(r"(\d+) skipped", log)
    note = "" if n == ref["pytest_passed"] else f"  FINDING: B200 {ref['pytest_passed']}"
    return (
        ok,
        f"pytest {'PASS' if ok else 'FAIL'}: {n} passed, {sk.group(1) if sk else 0} skipped{note}",
    )


def r30(run: Path, ref: dict[str, Any], lines: list[str]) -> bool:
    ok = rc_ok(run, "build")
    lines.append(f"build {'PASS' if ok else 'FAIL'}")
    t_ok, line = pytest_line(run, ref)
    lines.append(line)
    ok = ok and t_ok
    docs = [load(run / f"gate_{p}.json") for p in "ab"]
    if None in docs:
        lines.append("gate: FAIL (missing gate_a.json / gate_b.json; see gate_a.log)")
        return False
    a, b = docs
    assert a is not None and b is not None
    gate_ok = bool(a["pass"]) and bool(b["pass"])
    lines.append(
        f"gate (two processes): {'PASS' if gate_ok else 'FAIL'} (pass a={a['pass']} b={b['pass']})"
    )
    cmp = (
        json.loads(read(run / "compare.log").strip().splitlines()[-1] or "{}")
        if read(run / "compare.log")
        else {}
    )
    same = bool(cmp.get("identical"))
    n = len(a["digests"])
    full = "absent" not in read(run / "real.txt")
    want_keys = ref["digest_keys_full"] if full else ref["digest_keys"]
    note = "" if n == want_keys else f"  FINDING: B200 {want_keys}"
    lines.append(
        f"two-process digests {'PASS' if same else 'FAIL'}: {n} keys identical={same}{note}"
    )
    cases = a["projection_random"]["cases"]
    proj = bool(a["projection_random"]["within_tolerance"]) and bool(
        a["projection_random"]["deterministic"]
    )
    note = (
        ""
        if len(cases) == ref["projection_cases"]
        else f"  FINDING: B200 {ref['projection_cases']}"
    )
    lines.append(
        f"projection 3584->4096 (random): {'PASS' if proj else 'FAIL'} "
        f"({len(cases)} token counts){note}"
    )
    checks = a["cache"]["checks"]
    cache = all(checks.values())
    note = "" if sorted(checks) == ref["cache_checks"] else "  FINDING: check set differs from B200"
    lines.append(f"caption-state cache: {'PASS' if cache else 'FAIL'} ({len(checks)} checks){note}")
    real_ok = real_arm(run, a, ref, lines)
    # reported, not gated
    for arm, sets in a["tiny"].items():
        want = ref["tiny_invariance_reported"].get(arm, {})
        parts = []
        for k in ("fixture", "max_length"):
            s = sets[k]
            w = want.get(k, {})
            parts.append(
                f"{k} {s['equal']}/{s['placements']} equal "
                f"(B200 {w.get('equal', '?')}/{w.get('placements', '?')})"
            )
        lines.append(f"  reported {arm}: " + "; ".join(parts))
    return ok and gate_ok and same and proj and cache and real_ok


def real_arm(run: Path, a: dict[str, Any], ref: dict[str, Any], lines: list[str]) -> bool:
    """Real T5Gemma encoder arm and real y_proj. Missing weights are reported, not passed."""
    state = read(run / "real.txt").strip()
    if "absent" in state:
        lines.append(f"real-encoder arm not run (weights absent): {state}")
        lines.append("INCOMPLETE")
        return False
    n = len(a["digests"])
    note = "" if n == ref["digest_keys_full"] else f"  FINDING: B200 {ref['digest_keys_full']}"
    lines.append(f"digest keys with the real arms: {n}{note}")
    ok = True
    for arm, want in ref["real_tables_reported"].items():
        doc = a.get(arm)
        if not isinstance(doc, dict) or "fixture" not in doc:
            lines.append(f"{arm}: FAIL (arm missing: {doc})")
            ok = False
            continue
        rep = bool(doc["repeat_equal"])
        ok = ok and rep
        parts = []
        for k in ("fixture", "max_length"):
            s, w = doc[k], want[k]
            parts.append(
                f"{k} {s['equal']}/{s['placements']} equal, max abs diff {s['max_abs_diff']} "
                f"(B200 {w['equal']}/{w['placements']}, {w['max_abs_diff']})"
            )
        lines.append(f"  reported {arm}: repeat_equal {rep}; " + "; ".join(parts))
    for variant, want_n in ref["projection_real_cases"].items():
        pr = a.get("projection_real", {}).get(variant)
        good = bool(pr) and bool(pr["within_tolerance"]) and bool(pr["deterministic"])
        n = len(pr["cases"]) if pr else 0
        note = "" if n == want_n else f"  FINDING: B200 {want_n}"
        lines.append(
            f"real y_proj {variant}: {'PASS' if good else 'FAIL'} ({n} token counts){note}"
        )
        ok = ok and good
    return ok


def w30(run: Path, lines: list[str]) -> bool:
    enc, yp = rc_ok(run, "encoder"), rc_ok(run, "yproj")
    lines.append(f"encoder weights fetch {'PASS' if enc else 'FAIL'} (see fetch_encoder.log)")
    lines.append(f"Vidu y_proj shards fetch {'PASS' if yp else 'FAIL'} (SHA-256 pinned)")
    return enc and yp


def r37(run: Path, ref: dict[str, Any], lines: list[str]) -> bool:
    ok = rc_ok(run, "build")
    lines.append(f"build {'PASS' if ok else 'FAIL'}")
    t_ok, line = pytest_line(run, ref)
    lines.append(line)
    ok = ok and t_ok
    docs = [load(run / f"proc{p}.json") for p in "12"]
    if None in docs:
        lines.append("audit: FAIL (missing proc1.json / proc2.json; see proc1.log)")
        return False
    a, b = docs
    assert a is not None and b is not None
    gates = a["results"]["gates"]
    gate_ok = bool(a["gated_pass"]) and bool(b["gated_pass"])
    repro = bool(a["reproducible"]) and bool(b["reproducible"])
    same = a["digest"] == b["digest"]
    missing = [g for g in ref["gates"] if g not in gates]
    lines.append(
        f"gates (two processes): {'PASS' if gate_ok else 'FAIL'}; {len(gates) - 1} gates, "
        f"missing vs B200: {missing or 'none'}"
    )
    lines.append(
        f"in-process repeats {'PASS' if repro else 'FAIL'}; "
        f"two-process digest {'PASS' if same else 'FAIL'} (equal={same})"
    )
    run_tp = a["results"]["config"]["tp_sizes_run"]
    lines.append(
        f"world {a['env']['world']}; TP sizes run: {run_tp}; "
        f"not run here: {[t for t in (1, 2, 4, 8) if t not in run_tp]}"
    )
    bad = 0
    for tp in run_tp:
        for layer, cell in a["results"]["tp"][str(tp)].items():
            want = ref["cells"].get(f"tp{tp}/{layer}", {})
            got = {"strict": cell["strict"]["collectives"]}
            got.update({k: v["collectives"] for k, v in cell["arms"].items() if "collectives" in v})
            for arm, c in got.items():
                w = want.get(arm)
                same_acct = (
                    w is not None
                    and w["calls"] == c["total_calls"]
                    and w["recv_bytes"] == c["total_recv_bytes"]
                )
                bad += not same_acct
                if not same_acct:
                    lines.append(
                        f"  FINDING tp{tp}/{layer}/{arm}: calls {c['total_calls']} "
                        f"bytes {c['total_recv_bytes']} vs B200 {w}"
                    )
    lines.append(
        f"collective calls and payload bytes vs B200 (TP {run_tp}): "
        f"{'identical' if not bad else f'{bad} FINDING(S)'}"
    )
    lines.append("drift (relative L2) is reported in proc1.json; not compared with B200")
    return ok and gate_ok and repro and same


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("w30", "r30", "r37"))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())[args.stage if args.stage != "w30" else "r30"]
    lines: list[str] = []
    try:
        if args.stage == "w30":
            ok = w30(args.run, lines)
        else:
            ok = (r30 if args.stage == "r30" else r37)(args.run, ref, lines)
    except (KeyError, ValueError, TypeError) as exc:
        lines.append(f"FAIL: could not read the results ({type(exc).__name__}: {exc})")
        ok = False
    incomplete = "INCOMPLETE" in lines and not any("FAIL" in x for x in lines)
    lines[:] = [x for x in lines if x != "INCOMPLETE"]
    verdict = "INCOMPLETE (real-encoder arm not run: weights absent)" if incomplete else None
    for line in lines:
        print(line)
    print(f"STAGE {args.stage} {verdict or ('PASS' if ok else 'FAIL')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
