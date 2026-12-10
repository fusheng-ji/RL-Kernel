"""Verdict for one stage of the rows 18-20 real-weight handoff.

    python check.py w0|w1 <run dir> --reference <b200-reference.json>

w0: the four files downloaded and verified.
w1: weights verified, _C built in this checkout, and for each of rows 18, 19, 20: rc 0,
gate ``pass`` true, ``real_block1`` ran (not skipped), every boolean check in the JSON
true, and the same number of boolean checks as on B200 (36 / 24 / 18, of which 6 / 1 / 1
are real-weight checks). Counts only: H100 values are never compared with B200 values.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterator


def rc(run: Path) -> dict[str, int]:
    path = run / "rc.txt"
    text = path.read_text() if path.exists() else ""
    return {m[1]: int(m[2]) for m in re.finditer(r"(\w+) rc=(-?\d+)", text)}


def bools(node: Any, path: str = "") -> Iterator[tuple[str, bool]]:
    if isinstance(node, bool):
        yield path, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from bools(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from bools(v, f"{path}[{i}]")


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
        lines.append(("all files verified" in log, "4 files match the pinned SHA-256"))
    else:
        ref = json.loads(args.reference.read_text())
        for key in ("verify", "build"):
            lines.append((codes.get(key) == 0, f"{key} rc={codes.get(key)}"))
        env = (args.run / "env.txt").read_text() if (args.run / "env.txt").exists() else ""
        lines.append(("in_tree True" in env, "_C built in this checkout"))
        for row, want in ref["rows"].items():
            lines.append((codes.get(row) == 0, f"{row} rc={codes.get(row)}"))
            path = args.run / f"{row}.json"
            doc = json.loads(path.read_text()) if path.exists() else {}
            real = doc.get("real_block1")
            checks = list(bools(doc))
            false = [p for p, v in checks if not v]
            n_real = sum(p.startswith(".real_block1") for p, _ in checks)
            lines.append((doc.get("pass") is True, f"{row} pass={doc.get('pass')}"))
            lines.append(
                (isinstance(real, dict), f"{row} real_block1 ran: {isinstance(real, dict)}")
            )
            lines.append((not false, f"{row} false checks: {false or 'none'}"))
            lines.append(
                (
                    len(checks) == want["checks"] and n_real == want["real_checks"],
                    f"{row} checks {len(checks)} (B200 {want['checks']}), "
                    f"real-weight {n_real} (B200 {want['real_checks']})",
                )
            )

    for ok, text in lines:
        print(("PASS " if ok else "FAIL ") + text)
    verdict = all(ok for ok, _ in lines)
    passed = sum(ok for ok, _ in lines)
    print(f"VERDICT {args.stage} {'PASS' if verdict else 'FAIL'} ({passed}/{len(lines)})")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
