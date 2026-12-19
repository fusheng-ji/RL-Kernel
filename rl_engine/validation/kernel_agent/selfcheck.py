# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Run the gate on the hand-written kernel and on every deliberately bad candidate.

Exits 0 only if the good kernel is accepted and each bad one is rejected at its stage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rl_engine.validation.kernel_agent import faults
from rl_engine.validation.kernel_agent.evaluate import Judge


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--heldout-seed-file", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="candidate names (default: all)")
    args = parser.parse_args()
    base = "host" if args.device == "cpu" else "handwritten"
    expected: dict[str, str | None] = {base: None, **faults.EXPECTED_STAGE}
    results = {}
    for name in args.only or expected:
        root = args.out / "candidates"
        source = (
            faults.copy_baseline(base, root)
            if name == base
            else faults.write_fault(name, root, base=base)
        )
        judge = Judge(
            args.out / name,
            device=args.device,
            seed=int(args.heldout_seed_file.read_text()),
            targets=json.loads(args.targets.read_text()),
            references=args.references,
        )
        report = judge.run(source)
        results[name] = {
            "expected": expected[name],
            "rejected_at": report["rejected_at"],
            "ok": report["rejected_at"] == expected[name],
            "reasons": report["reasons"][:3],
            "isolation": report["isolation"],
            "seconds": report["seconds"]["total"],
        }
        print(name, json.dumps(results[name]), flush=True)
    (args.out / "selfcheck.json").write_text(json.dumps(results, indent=1) + "\n")
    return 0 if all(r["ok"] for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
