"""Verdict for one stage of the row 14 real-weight handoff.

    python check.py w0|w1 <run dir> --reference <b200-reference.json>

w0: the three files downloaded and verified.
w1: weights verified, _C built, FA4 present, the gate passed, and the run covers the
same cells as the B200 reference: every (fixture, arm) with the same number of runs
and compared entries, including the real-weight fixture ``avatar-mini-real-L0-1``.
Counts only: H100 digests are never compared with B200 digests.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REAL = "avatar-mini-real-L0-1"


def rc(run: Path) -> dict[str, int]:
    path = run / "rc.txt"
    text = path.read_text() if path.exists() else ""
    return {m[1]: int(m[2]) for m in re.finditer(r"(\w+) rc=(-?\d+)", text)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("w0", "w1"))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    codes = rc(args.run)
    lines: list[tuple[bool, str]] = []

    if args.stage == "w0":
        log = (args.run / "fetch.log").read_text() if (args.run / "fetch.log").exists() else ""
        lines.append((codes.get("fetch") == 0, f"fetch rc={codes.get('fetch')}"))
        lines.append(("all files verified" in log, "3 files match the pinned SHA-256"))
    else:
        ref = json.loads(args.reference.read_text())
        for key in ("verify", "build", "row14"):
            lines.append((codes.get(key) == 0, f"{key} rc={codes.get(key)}"))
        env = (args.run / "env.txt").read_text() if (args.run / "env.txt").exists() else ""
        lines.append(("fa4 True" in env, "FA4 available (strict arm)"))
        lines.append(("in_tree True" in env, "_C built in this checkout"))
        path = args.run / "row14.json"
        doc = json.loads(path.read_text()) if path.exists() else {"runs": [], "summary": {}}
        summary = doc.get("summary", {})
        lines.append((doc.get("pass") is True, f"gate pass={doc.get('pass')}"))
        for key, want in ref["summary"].items():
            got = summary.get(key)
            lines.append((got == want, f"summary.{key} {got} (B200 {want})"))
        cells: dict[str, dict[str, int]] = {}
        for r in doc.get("runs", []):
            c = cells.setdefault(f"{r['fixture']}/{r['arm']}", {"runs": 0, "compared_entries": 0})
            c["runs"] += 1
            c["compared_entries"] += r["report"]["compared_entries"]
        for name, want in ref["cells"].items():
            got = cells.get(name)
            tag = " (real weights)" if name.startswith(REAL) else ""
            lines.append((got == want, f"{name}{tag}: {got} (B200 {want})"))
        extra = sorted(set(cells) - set(ref["cells"]))
        lines.append((not extra, f"no cells beyond the reference {extra or ''}".rstrip()))

    for ok, text in lines:
        print(("PASS " if ok else "FAIL ") + text)
    verdict = all(ok for ok, _ in lines)
    passed = sum(ok for ok, _ in lines)
    print(f"VERDICT {args.stage} {'PASS' if verdict else 'FAIL'} ({passed}/{len(lines)})")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
