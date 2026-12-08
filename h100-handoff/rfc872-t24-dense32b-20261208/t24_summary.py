"""Summarize the t24 stages from their JUnit files: per stage and per shape group, and the gates."""

import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def cases(path: Path) -> list[tuple[str, str]] | None:
    if not path.exists():
        return None
    out = []
    for case in ET.parse(path).getroot().iter("testcase"):
        outcome = "passed"
        for tag in ("failure", "error", "skipped"):
            if case.find(tag) is not None:
                outcome = {"failure": "failed", "error": "failed", "skipped": "skipped"}[tag]
        out.append((case.get("name", ""), outcome))
    return out


def main(out: str) -> int:
    root = Path(out) / "stages"
    selected = os.environ.get("T24_STAGES", "S1 S2 S3").split()
    ok = True
    for stage, key in (
        ("S1-ffn-fusion", r"(4096-3072|4096-3584|5120-6400)"),
        ("S2-decode-gqa", r"(q8kv2|q16kv2|q8kv1)"),
        ("S3-capacity", r"(test_\w+)"),
    ):
        if stage.split("-")[0] not in selected:
            print(f"{stage}: not selected (T24_STAGES)")
            continue
        got = cases(root / f"{stage}.xml")
        if got is None:
            print(f"{stage}: NOT RUN")
            ok = False
            continue
        groups: dict[str, Counter] = {}
        for name, outcome in got:
            m = re.search(key, name)
            groups.setdefault(m.group(1) if m else "other", Counter())[outcome] += 1
        for group, count in sorted(groups.items()):
            print(f"{stage} {group}: " + ", ".join(f"{k} {v}" for k, v in sorted(count.items())))
        if stage == "S2-decode-gqa":
            control = groups.get("q8kv2", Counter())
            if control["failed"] or not control["passed"]:
                print(
                    "S2 gate: INCONCLUSIVE (ratio-4 control did not all pass: "
                    "the setup does not model the contract, or did not run)"
                )
                ok = False
                continue
            ratio8 = groups.get("q16kv2", Counter()) + groups.get("q8kv1", Counter())
            verdict = (
                "PASS" if ratio8["passed"] and not ratio8["failed"] else "FAIL (gap confirmed)"
            )
            print(f"S2 gate: {verdict}")
            ok &= verdict == "PASS"
        else:
            failed = sum(c["failed"] for c in groups.values())
            passed = sum(c["passed"] for c in groups.values())
            print(f"{stage} gate: {'PASS' if passed and not failed else 'FAIL'}")
            ok &= bool(passed) and not failed
    scope = "" if selected == ["S1", "S2", "S3"] else f" (selected: {' '.join(selected)})"
    print(("ALL GATES PASS" if ok else "NOT ALL GATES PASS") + scope)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
