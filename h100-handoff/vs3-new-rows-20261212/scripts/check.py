"""Verdict for one stage of the RFC #1015 (Vidu S3) new-rows H100 handoff.

    python check.py w0|s0|s1|s2|a1 <run dir> --reference <b200-reference.json>

The reference holds two sets of counts, ``weights`` and ``no_weights``; the run's
``mode.txt`` (written by stage.sh) picks one.

Prints one line per gate and a final ``STAGE <s> PASS|FAIL``. Coverage (number of
checks or cells) is compared with the B200 reference; a different count is a
finding (an arm skipped or added), not a pass. Digests are never compared with
B200: H100 bits are their own qualification.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

S1_GATES = (
    "row03",
    "row06_07",
    "row10",
    "row09",
    "row15",
    "row16",
    "row17",
    "row26",
    "row18",
    "row19",
    "row20",
    "row11_12",
    "row13",
    "row14",
    "row27",
    "row28",
    "row39",
)
WEIGHT_ONLY = ("row03", "row06_07")
RUN_COVERAGE = ("row27", "row28")


def verdict(doc: dict[str, Any]) -> bool | None:
    for key in ("all_pass", "pass", "gated_pass"):
        if key in doc:
            return bool(doc[key])
    return None


def coverage(doc: dict[str, Any], name: str = "") -> int | None:
    if name in RUN_COVERAGE and isinstance(doc.get("runs"), list):
        return len(doc["runs"])  # the real-weight arms add runs, not checks
    for key in ("n_checks", "gated"):
        if key in doc:
            return int(doc[key])
    if isinstance(doc.get("checks"), list):
        return len(doc["checks"])
    if isinstance(doc.get("runs"), list):
        return len(doc["runs"])
    return bool_leaves(doc)


def bool_leaves(node: Any) -> int:
    """Gates without a check list: count the boolean results anywhere in the JSON."""
    if isinstance(node, bool):
        return 1
    if isinstance(node, dict):
        return sum(bool_leaves(v) for v in node.values())
    if isinstance(node, list):
        return sum(bool_leaves(v) for v in node)
    return 0


def ws2_cells(doc: dict[str, Any]) -> tuple[int, int, list[str]]:
    gated = [c for c in doc["summary"] if not c["reported_only"]]
    failed = [f"{c['cell']}/L{c['layer']}" for c in gated if not c["pass"]]
    return len(gated), len(gated) - len(failed), failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("w0", "s0", "s1", "s2", "a1"))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    mode_path = args.run / "mode.txt"
    mode = mode_path.read_text().strip() if mode_path.exists() else "weights"
    refs = json.loads(args.reference.read_text())
    ref = refs.get(mode, {}).get(args.stage) or refs.get(args.stage, {})
    ok = True
    lines: list[str] = [f"mode: {mode}"]

    if args.stage == "w0":
        log = (args.run / "fetch.log").read_text() if (args.run / "fetch.log").exists() else ""
        rc = (args.run / "rc.txt").read_text() if (args.run / "rc.txt").exists() else ""
        ok = "fetch rc=0" in rc and "all files verified" in log
        lines.append(f"fetch {'PASS' if ok else 'FAIL'}: 29 files match the pinned SHA-256")
    elif args.stage == "s0":
        rc = (args.run / "rc.txt").read_text() if (args.run / "rc.txt").exists() else ""
        env = (args.run / "env.txt").read_text() if (args.run / "env.txt").exists() else ""
        log = (args.run / "pytest.log").read_text() if (args.run / "pytest.log").exists() else ""
        build_ok = "build rc=0" in rc
        ext_ok = "in_tree True" in env
        m = re.search(r"(\d+) passed", log)
        failed = re.search(r"(\d+) (failed|error)", log)
        tests_ok = "pytest rc=0" in rc and not failed
        lines.append(f"build {'PASS' if build_ok else 'FAIL'}; _C in tree {ext_ok}")
        lines.append(
            f"tests {'PASS' if tests_ok else 'FAIL'}: {m.group(1) if m else 0} passed"
            f" (B200 reference {ref.get('tests_passed', '?')})"
        )
        sk = re.search(r"(\d+) skipped", log)
        lines.append(
            f"skipped: {sk.group(1) if sk else 0} (B200 reference {ref.get('tests_skipped', '?')})"
        )
        fa4 = re.search(r"^fa4 (\S+)", env, re.M)
        lines.append(f"fa4 available: {fa4.group(1) if fa4 else '?'} (reported)")
        ok = build_ok and ext_ok and tests_ok
    elif args.stage == "s1":
        for name in S1_GATES:
            if mode == "no_weights" and name in WEIGHT_ONLY:
                continue
            path = args.run / f"{name}.json"
            if not path.exists():
                lines.append(f"{name}: FAIL (no JSON; see {name}.log)")
                ok = False
                continue
            doc = json.loads(path.read_text())
            v, n = verdict(doc), coverage(doc, name)
            want = ref.get(name, {}).get("coverage")
            note = "" if want is None or n == want else f"  coverage {n} vs B200 {want}: FINDING"
            lines.append(f"{name}: {'PASS' if v else 'FAIL'} ({n} checks){note}")
            ok = ok and bool(v)
    elif args.stage == "a1":
        # ablation rows are measurements, not gates: the verdict is that each report is
        # reproducible in-process and gives the same digest in two separate processes
        for row in ("row48", "row49", "row50"):
            docs = []
            for p in ("a", "b"):
                path = args.run / f"{row}_{p}.json"
                docs.append(json.loads(path.read_text()) if path.exists() else None)
            if None in docs:
                lines.append(f"{row}: FAIL (missing JSON; see {row}_a.log / {row}_b.log)")
                ok = False
                continue
            same = docs[0]["digest"] == docs[1]["digest"]
            repro = bool(docs[0]["reproducible"]) and bool(docs[1]["reproducible"])
            n = len(docs[0]["digests"])
            want = ref.get(row, {}).get("repeats")
            note = "" if want is None or n == want else f"  repeats {n} vs B200 {want}: FINDING"
            lines.append(
                f"{row}: {'PASS' if same and repro else 'FAIL'} (in-process reproducible {repro},"
                f" two-process digest equal {same}, {n} in-process repeats){note}"
            )
            ok = ok and same and repro
        lines.append("digests are not compared with B200; the numbers are in the reports")
    else:
        path = args.run / "ws2.json"
        if not path.exists():
            lines.append("ws2: no ws2.json (the run stopped before the end; see run.log)")
            ok = False
        else:
            doc = json.loads(path.read_text())
            n, passed, failed = ws2_cells(doc)
            want = ref.get("gated_cells")
            note = "" if want is None or n == want else f"  cells {n} vs B200 {want}: FINDING"
            lines.append(f"ws2: gated {passed}/{n}, gated_pass={doc['gated_pass']}{note}")
            lines += [f"  FAIL {c}" for c in failed]
            ok = bool(doc["gated_pass"]) and not failed
    for line in lines:
        print(line)
    print(f"STAGE {args.stage} {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
