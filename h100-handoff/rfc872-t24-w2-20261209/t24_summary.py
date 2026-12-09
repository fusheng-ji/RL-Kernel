"""Summarize the W stages from their JUnit files: per stage and shape group, and the gates.

Gate per stage: the Qwen3-8B control groups all pass, then every Qwen3-32B group passes
= PASS; a 32B failure with green controls = FAIL (gap at 32B); a control failure =
INCONCLUSIVE (environment or setup, not the shape).
"""

import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# stage: (group regex on the test id, control regex on the group)
STAGES = {
    "W1-gemm": (r"((?:8b|32b)-[a-z_]+-(?:cublaslt_nosplitk|sm90))", r"^8b-"),
    "W2-rope": (r"\[(h\d+)-", r"^h(2|8)$"),
    "W3-logp": (r"(k\d+-v\d+)", r"^k4096-"),
}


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
    selected = os.environ.get("T24_STAGES", "W1 W2 W3").split()
    ok = True
    for stage, (key, control) in STAGES.items():
        if stage.split("-")[0] not in selected:
            print(f"{stage}: not selected (T24_STAGES)")
            continue
        got = cases(root / f"{stage}.xml")
        if not got:
            print(f"{stage}: NOT RUN")
            ok = False
            continue
        groups: dict[str, Counter] = {}
        for name, outcome in got:
            m = re.search(key, name)
            groups.setdefault(m.group(1) if m else "other", Counter())[outcome] += 1
        for group, count in sorted(groups.items()):
            print(f"{stage} {group}: " + ", ".join(f"{k} {v}" for k, v in sorted(count.items())))
        ctrl = sum((c for g, c in groups.items() if re.search(control, g)), Counter())
        rest = sum((c for g, c in groups.items() if not re.search(control, g)), Counter())
        if ctrl["failed"] or ctrl["skipped"] or not ctrl["passed"]:
            verdict = "INCONCLUSIVE (8B control did not all pass)"
        elif rest["failed"] or rest["skipped"] or not rest["passed"]:
            verdict = "FAIL (32B gap: control green)"
        else:
            verdict = "PASS"
        print(f"{stage} gate: {verdict}")
        ok &= verdict == "PASS"
    scope = "" if selected == ["W1", "W2", "W3"] else f" (selected: {' '.join(selected)})"
    print(("ALL GATES PASS" if ok else "NOT ALL GATES PASS") + scope)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
