"""Verdict for one B1 run (TRUSTED / NOT_TRUSTED), from its directory only.

Task 17's checks (t17_check.py, run against the t18 tree and pins): completed with every planned
update, probe and driver on the t18 tree, revisions equal to the pins, no fused-RoPE lines (a strict
arm replaces RoPE), every HF checkpoint written. Plus, for pilot a:
  - consistency.json: the strict same-version zero-mismatch gate PASS;
  - matching-preflight.json and matching.json: matched against the reference (B0) run on every
    protocol control except the arm-only keys; when REF is "-" (no B0 run yet) the preflight was
    against B0's plan and matching.json is not required (the report checks it later).

usage: python3 t18_check.py RUN_DIR REF   (prints JSON; exit 0 = TRUSTED)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T17_CHECK = HERE.parent / "rfc872-t17-baseline-20261201" / "t17_check.py"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> int:
    run, ref = Path(sys.argv[1]), sys.argv[2]
    env = dict(os.environ, T17_TREE=os.environ["T18_TREE"], T17_OUT=os.environ["T18_OUT"])
    out = subprocess.run([sys.executable, str(T17_CHECK), str(run)], env=env,
                         capture_output=True, text=True, check=False)  # fmt: skip
    try:
        base = json.loads(out.stdout)
    except ValueError:
        base = {"problems": [f"t17_check.py failed: {out.stderr[-500:]}"], "facts": {}}
    problems = list(base.get("problems", []))
    facts = dict(base.get("facts", {}))
    # t17_check names the t18 tree "t17 tree" in its messages; the check itself is the same.
    problems = [p.replace("T17_TREE", "T18_TREE") for p in problems]

    gate = _json(run / "consistency.json")
    facts["consistency"] = None if gate is None else {
        k: gate.get(k) for k in ("verdict", "same_version_tokens", "same_version_mismatch",
                                 "updates_with_same_version_tokens", "first_mismatch_update")
    }  # fmt: skip
    if gate is None:
        problems.append("same-version zero-mismatch gate: consistency.json missing")
    elif gate.get("verdict") != "PASS":
        problems.append(
            f"same-version zero-mismatch gate: {gate.get('verdict')} {gate.get('problems')}"
        )

    for name, required in (("matching-preflight.json", True), ("matching.json", ref != "-")):
        result = _json(run / name)
        facts[name] = (
            None
            if result is None
            else {
                "matched": result.get("matched"),
                "mismatched_controls": result.get("mismatched_controls"),
                "reference": result.get("reference"),
                "allowed": [d["key"] for d in result.get("allowed_revision_differences", [])],
            }
        )
        if result is None:
            if required:
                problems.append(f"{name} missing")
        elif not result.get("matched"):
            problems.append(f"{name}: not matched {result.get('mismatched_controls')}")
    early = _json(run / "consistency-early.json")
    if early is not None:
        facts["consistency_early_updates"] = early.get("updates")
    if (run / "projection.txt").is_file():
        facts["projection"] = (run / "projection.txt").read_text().strip()
    print(json.dumps({"verdict": "NOT_TRUSTED" if problems else "TRUSTED", "problems": problems,
                      "facts": facts}, indent=2, sort_keys=True))  # fmt: skip
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
