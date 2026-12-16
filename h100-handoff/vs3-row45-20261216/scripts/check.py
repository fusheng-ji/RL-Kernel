"""Verdict for the RFC #1015 (Vidu S3) row 45 H100 handoff.

    python check.py r45 <run dir> --reference <b200-reference.json>

Prints one line per gate and a final ``STAGE r45 PASS|FAIL``. Gates: build, pytest, both gate
processes pass, strict arms bitwise equal in every chunk (first differing chunk None), eviction
counts follow the rule, replay windows all pass, cache-rebuild checks pass, report-only arms differ
(metric sensitive), the two processes give the same digest. Coverage (test count, chunks, entries,
windows, eviction counts, first differing chunks, window pass counts) is compared with the B200
reference; a different number is a FINDING, not a pass. Digests and drift magnitudes are never
compared with B200 (H100 bits are their own qualification).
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


def pick(d: dict[str, Any], keys: Any) -> dict[str, Any]:
    return {k: d[k] for k in keys}


COUNTS = (
    "chunks_compared",
    "chunks_bitwise_equal",
    "entries_compared",
    "first_differing_chunk",
    "windows",
    "windows_passed",
)


def fixture(f: dict[str, Any], ref: dict[str, Any], lines: list[str]) -> bool:
    ok = bool(f["pass"])
    name = f["fixture"]
    findings: list[str] = []
    for k in ("variant", "hidden_size", "layers", "body_chunks", "cache_frames", "sink_frames"):
        if f[k] != ref[k]:
            findings.append(f"{k} {f[k]} vs B200 {ref[k]}")
    if len(f["windows"]) != ref["n_windows"]:
        findings.append(f"windows {len(f['windows'])} vs B200 {ref['n_windows']}")
    for k in ("prompt_updates", "reference_updates"):
        if f[k] != ref[k]:
            findings.append(f"{k} {f[k]} vs B200 {ref[k]}")
    arms = f["arms"]
    if sorted(arms) != sorted(ref["arms"]):
        findings.append(f"arms {sorted(arms)} vs B200 {sorted(ref['arms'])}")
    for an, arm in arms.items():
        want = ref["arms"].get(an)
        s = arm["strict_equal"]
        arm_ok = (
            bool(arm["pass"])
            and s["first_differing_chunk"] is None
            and s["chunks_bitwise_equal"] == s["chunks_compared"]
            and s["windows_passed"] == s["windows"]
            and bool(arm["evicted_matches_rule"])
        )
        ok = ok and arm_ok
        lines.append(
            f"  {name}/{an}: {'PASS' if arm_ok else 'FAIL'}: {s['chunks_bitwise_equal']}/"
            f"{s['chunks_compared']} chunks bitwise equal, first differing chunk "
            f"{s['first_differing_chunk']}, windows {s['windows_passed']}/{s['windows']}, "
            f"evicted {arm['evicted_count']} (rule {arm['evicted_matches_rule']})"
        )
        if want is None:
            continue
        if arm["evicted_count"] != want["evicted_count"]:
            findings.append(f"{an} evicted {arm['evicted_count']} vs B200 {want['evicted_count']}")
        if len(arm["per_chunk"]) != want["per_chunk_rows"]:
            findings.append(f"{an} per-chunk rows {len(arm['per_chunk'])} vs {want['per_chunk_rows']}")
        if pick(s, COUNTS) != want["strict_equal"]:
            findings.append(f"{an} strict counts {pick(s, COUNTS)} vs B200 {want['strict_equal']}")
        ro = arm["report_only_arms"]
        if sorted(ro) != sorted(want["report_only"]):
            findings.append(f"{an} report-only arms {sorted(ro)} vs B200 {sorted(want['report_only'])}")
        for rn, r in ro.items():
            sens = bool(r["differs"])
            ok = ok and sens
            w = want["report_only"].get(rn, {})
            lines.append(
                f"    report-only {rn}: {'differs (sensitive)' if sens else 'FAIL: did not differ'}; "
                f"first differing chunk {r['first_differing_chunk']} (B200 "
                f"{w.get('first_differing_chunk', '?')}), chunks equal {r['chunks_bitwise_equal']}/"
                f"{r['chunks_compared']} (B200 {w.get('chunks_bitwise_equal', '?')}), windows passed "
                f"{r['windows_passed']}/{r['windows']} (B200 {w.get('windows_passed', '?')})"
            )
            if w and pick(r, COUNTS) != w:
                findings.append(f"{an}/{rn} counts differ from B200 (reported, not gated)")
    cr = f["cache_rebuild"]
    wcr = ref["cache_rebuild"]
    cache_ok = bool(cr["pass"]) and all(
        c["fresh_session_equal"] and c["update_takes_effect_at_chunk"]
        for c in cr["fresh_session_checks"]
    )
    ok = ok and cache_ok
    got = [
        pick(c, ("update", "chunk", "window", "first_drift", "without_update_first_differing_chunk"))
        for c in cr["fresh_session_checks"]
    ]
    lines.append(
        f"  {name} cache rebuild: {'PASS' if cache_ok else 'FAIL'} ({len(got)} fresh-session checks"
        + "".join(
            f"; {k} {cr[k]}" for k in ("caption_rebuilt_at", "reference_rebuilt_at") if k in cr
        )
        + ")"
    )
    if got != wcr["fresh_session_checks"]:
        findings.append("fresh-session checks differ from B200")
    for k in ("caption_expected", "caption_rebuilt_at", "reference_expected", "reference_rebuilt_at"):
        if cr.get(k) != wcr.get(k):
            findings.append(f"cache {k} {cr.get(k)} vs B200 {wcr.get(k)}")
    for x in findings:
        lines.append(f"  FINDING {name}: {x}")
    return ok


def r45(run: Path, ref: dict[str, Any], lines: list[str]) -> bool:
    ok = rc_ok(run, "build")
    lines.append(f"build {'PASS' if ok else 'FAIL'}")
    log = read(run / "pytest.log")
    m = re.search(r"(\d+) passed", log)
    failed = re.search(r"(\d+) (failed|error)", log)
    t_ok = rc_ok(run, "pytest") and not failed and m is not None
    n = int(m.group(1)) if m else 0
    sk = re.search(r"(\d+) skipped", log)
    note = "" if n == ref["pytest_passed"] else f"  FINDING: B200 {ref['pytest_passed']}"
    lines.append(
        f"pytest {'PASS' if t_ok else 'FAIL'}: {n} passed, {sk.group(1) if sk else 0} skipped{note}"
    )
    ok = ok and t_ok
    docs = [load(run / f"proc{p}.json") for p in "12"]
    if None in docs or not (rc_ok(run, "proc1") and rc_ok(run, "proc2")):
        lines.append("gate: FAIL (a process failed or proc*.json is missing; see proc1.log / proc2.log)")
        return False
    a, b = docs
    assert a is not None and b is not None
    gate_ok = bool(a["pass"]) and bool(b["pass"])
    same = a["digest"] == b["digest"]
    lines.append(
        f"gate (two processes): {'PASS' if gate_ok else 'FAIL'} (pass a={a['pass']} b={b['pass']}); "
        f"two-process digest {'PASS' if same else 'FAIL'} (equal={same}); "
        f"report-only arms all differ: {a['report_only_all_differ']}"
    )
    lines.append(
        f"device {a['device']} cc {a['capability']}; attention {a['strict']['backend']} / "
        f"{a['strict']['contract']} (B200 {ref['strict']['backend']} / {ref['strict']['contract']}); "
        f"seconds a={a['seconds']} b={b['seconds']} (B200 {ref['b200_seconds']['proc1']}-"
        f"{ref['b200_seconds']['proc2']} s per process incl. build-free runtime)"
    )
    fx_ok = True
    names = [f["fixture"] for f in a["fixtures"]]
    if sorted(names) != sorted(ref["fixtures"]):
        lines.append(f"  FINDING fixtures {names} vs B200 {sorted(ref['fixtures'])}")
    for f in a["fixtures"]:
        if f["fixture"] not in ref["fixtures"]:
            continue
        fx_ok = fixture(f, ref["fixtures"][f["fixture"]], lines) and fx_ok
    lines.append("drift magnitudes and digests are reported in proc1.json; not compared with B200")
    return ok and gate_ok and same and fx_ok and bool(a["report_only_all_differ"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("r45",))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())
    lines: list[str] = []
    try:
        ok = r45(args.run, ref, lines)
    except (KeyError, ValueError, TypeError) as exc:
        lines.append(f"FAIL: could not read the results ({type(exc).__name__}: {exc})")
        ok = False
    for line in lines:
        print(line)
    print(f"STAGE {args.stage} {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
