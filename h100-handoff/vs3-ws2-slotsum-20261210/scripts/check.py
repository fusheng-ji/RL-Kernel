"""Verdict for one stage of the RFC #1015 (Vidu S3) WS2 slot_sum H100 rerun.

    python check.py s0|s2a|s2|s3 <run dir> --reference <b200-reference.json>

Prints one line per gate and a final ``STAGE <s> PASS|FAIL``. Coverage (number of
tests or gated cells) is compared with the B200 reference; a different count is a
finding (an arm skipped or added), not a pass. Digests are never compared with
B200: H100 bits are their own qualification.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

# s0 runs these by node id in focus.log; each must report PASSED
FOCUS = (
    "test_vs3_grouped_gelu_gemm.py::test_empty_experts_get_exact_zero_weight_grads[False]",
    "test_vs3_grouped_gelu_gemm.py::test_empty_experts_get_exact_zero_weight_grads[True]",
    "test_vs3_ws2_parallel.py::test_select_routes_matches_the_golden_router_bitwise",
)


def read(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def ws2_cells(doc: dict[str, Any]) -> tuple[int, int, list[str]]:
    gated = [c for c in doc["summary"] if not c["reported_only"]]
    failed = [f"{c['cell']}/L{c['layer']}" for c in gated if not c["pass"]]
    return len(gated), len(gated) - len(failed), failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("s0", "s2a", "s2", "s3"))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text()).get(args.stage, {})
    ok = True
    lines: list[str] = []

    if args.stage == "s0":
        rc, env = read(args.run / "rc.txt"), read(args.run / "env.txt")
        log, focus = read(args.run / "pytest.log"), read(args.run / "focus.log")
        build_ok = "build rc=0" in rc
        ext_ok = "in_tree True" in env
        m = re.search(r"(\d+) passed", log)
        failed = re.search(r"(\d+) (failed|error)", log)
        tests_ok = "pytest rc=0" in rc and not failed
        n = int(m.group(1)) if m else 0
        want = ref.get("tests_passed")
        note = "" if want is None or n == want else f"  count {n} vs B200 {want}: FINDING"
        lines.append(f"build {'PASS' if build_ok else 'FAIL'}; _C in tree {ext_ok}")
        lines.append(f"tests {'PASS' if tests_ok else 'FAIL'}: {n} passed{note}")
        focus_ok = "focus rc=0" in rc
        for node in FOCUS:
            hit = re.search(re.escape(node) + r"\s+PASSED", focus)
            lines.append(f"  {node}: {'PASSED' if hit else 'MISSING or FAILED'}")
            focus_ok = focus_ok and bool(hit)
        ok = build_ok and ext_ok and tests_ok and focus_ok
    else:
        path = args.run / "ws2.json"
        if not path.exists():
            if args.stage == "s3":
                lines.append(
                    "ws2: no JSON here (expected on node 1 of s3; global rank 0 writes it)"
                )
            else:
                lines.append("ws2: no ws2.json (the run stopped before the end; see run.log)")
            ok = args.stage == "s3"
        else:
            doc = json.loads(path.read_text())
            n, passed, failed = ws2_cells(doc)
            want = ref.get("gated_cells")
            note = "" if want is None or n == want else f"  cells {n} vs B200 {want}: FINDING"
            lines.append(f"ws2: gated {passed}/{n}, gated_pass={doc['gated_pass']}{note}")
            lines += [f"  FAIL {c}" for c in failed]
            ok = bool(doc["gated_pass"]) and not failed
            for c in doc["summary"]:
                if c["reported_only"] and c.get("skipped_ranks"):
                    lines.append(
                        f"  reported-only {c['cell']}/L{c['layer']}:"
                        f" skipped on {c['skipped_ranks']} rank(s) (see run.log)"
                    )
    for line in lines:
        print(line)
    print(f"STAGE {args.stage} {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
