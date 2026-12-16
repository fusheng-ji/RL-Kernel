"""Verdict for the RFC #1015 (Vidu S3) rows 41 / 44 H100 handoff.

    python check.py r4144 <run dir> --reference <b200-reference.json>

Prints one line per step and a final ``STAGE r4144 PASS|FAIL``. Gates: build, pytest (no failure),
the row 41 gate in two processes, the row 44 gate at 10 steps in two processes and at 100 steps once:
every gate ``pass`` with all its gated checks passing. Coverage (pytest counts, gated check names and
counts, digest keys, the row 41 list of targets without gradient) is compared with the B200 reference;
a different one is a FINDING, not a pass. Digests, losses and timings are never compared with B200
(H100 bits are their own qualification): only the two H100 processes of a gate are compared with each
other (equal digests).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

GROUPS = {
    "g41": ("row 41 replay provider", ("g41_p1", "g41_p2")),
    "g44n10": ("row 44 update / sync, 10 steps", ("g44n10_p1", "g44n10_p2")),
    "g44n100": ("row 44 update / sync, 100 steps", ("g44n100",)),
}


def read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def rc_ok(run: Path, name: str) -> bool:
    return f"{name} rc=0" in read(run / "rc.txt")


def group(run: Path, key: str, ref: dict[str, Any], lines: list[str]) -> bool:
    title, names = GROUPS[key]
    want = ref["gates"][key]
    docs = []
    for n in names:
        d = load(run / f"{n}.json")
        if d is None or not rc_ok(run, n):
            lines.append(f"{title}: FAIL ({n} failed or {n}.json is missing; see {n}.log)")
            return False
        docs.append(d)
    ok = True
    for n, d in zip(names, docs):
        bad = [c["name"] for c in d["checks"] if c.get("gated", True) and not c["pass"]]
        gate_ok = bool(d["pass"]) and d["gated_pass"] == d["gated"] and not bad
        ok = ok and gate_ok
        lines.append(
            f"{title} [{n}]: {'PASS' if gate_ok else 'FAIL'} ({d['gated_pass']}/{d['gated']} gated checks, "
            f"{d['seconds']} s; B200 {want['seconds']} s); device {d['device']} cc {d['capability']}"
        )
        for b in bad:
            lines.append(f"    FAIL check {b}")
    d0 = docs[0]
    findings: list[str] = []
    if d0["gated"] != want["gated"]:
        findings.append(f"gated checks {d0['gated']} vs B200 {want['gated']}")
    got_names = [c["name"] for c in d0["checks"]]
    if got_names != want["checks"]:
        findings.append(f"check names differ: {sorted(set(got_names) ^ set(want['checks']))}")
    if sorted(d0["digests"]) != want["digest_keys"]:
        findings.append(f"digest keys {sorted(d0['digests'])} vs B200 {want['digest_keys']}")
    if want.get("structural_notes") is not None:
        got = [n for n in d0["notes"] if "without gradient" in n]
        if got != want["structural_notes"]:
            findings.append(f"targets without gradient {got} vs B200 {want['structural_notes']}")
    if len(docs) == 2:
        same = docs[0]["digests"] == docs[1]["digests"]
        ok = ok and same
        lines.append(f"  two-process digests: {'PASS' if same else 'FAIL'} (equal={same})")
    for n in d0["notes"]:
        if "loss" in n:
            lines.append(f"  {n} (B200 values not compared)")
    for f in findings:
        lines.append(f"  FINDING {key}: {f}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("r4144",))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())
    run = args.run
    lines: list[str] = []
    try:
        ok = rc_ok(run, "build")
        lines.append(f"build {'PASS' if ok else 'FAIL'}")
        log = read(run / "pytest.log")
        m = re.search(r"(\d+) passed", log)
        failed = re.search(r"(\d+) (failed|error)", log)
        t_ok = rc_ok(run, "pytest") and not failed and m is not None
        n = int(m.group(1)) if m else 0
        sk = re.search(r"(\d+) skipped", log)
        skipped = int(sk.group(1)) if sk else 0
        note = ""
        if n != ref["pytest"]["passed"] or skipped != ref["pytest"]["skipped"]:
            note = f"  FINDING: B200 {ref['pytest']['passed']} passed, {ref['pytest']['skipped']} skipped"
        lines.append(f"pytest {'PASS' if t_ok else 'FAIL'}: {n} passed, {skipped} skipped{note}")
        ok = ok and t_ok
        for key in GROUPS:
            ok = group(run, key, ref, lines) and ok
        lines.append("digests, losses and timings are reported in the JSON files; not compared with B200")
    except (KeyError, ValueError, TypeError) as exc:
        lines.append(f"FAIL: could not read the results ({type(exc).__name__}: {exc})")
        ok = False
    for line in lines:
        print(line)
    print(f"STAGE {args.stage} {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
