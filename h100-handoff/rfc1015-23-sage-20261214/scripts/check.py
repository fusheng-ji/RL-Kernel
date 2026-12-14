"""Verdict of the row 23 H100 stage: ``check.py <run> --reference <b200-reference.json>``.

Gates (each prints ``GATE name PASS|FAIL``): both repeats exit 0 and pass every gated check of
``row23_sage_audit.py``; the SM90 kernel section ran; the pinned SageAttention version and
dispatch table hold; the INT8 quantiser checks are bitwise on H100 as on B200; the kernel is
deterministic; the two repeats report the same pass / fail per check and the same kernel error
numbers. Error magnitudes and the invariance probes are printed as NOTE lines, never gated.
Exit code is always 0 (the verdict is the printed text).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    a = ap.parse_args()
    ref = json.loads(a.reference.read_text())
    ok = True

    def gate(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"GATE {name} {'PASS' if cond else 'FAIL'} {extra}".rstrip())

    reps = []
    for rep in (0, 1):
        p = a.run / f"row23-rep{rep}.json"
        reps.append(json.loads(p.read_text()) if p.exists() else None)
    rcs = (a.run / "rc.txt").read_text() if (a.run / "rc.txt").exists() else ""
    for rep, r in enumerate(reps):
        gate(f"rep{rep}.report_exists", r is not None)
        if r is None:
            continue
        gate(f"rep{rep}.rc0", f"row23-rep{rep} rc=0" in rcs)
        gate(f"rep{rep}.gated_pass", r["pass"], f"{r['gated_pass']}/{r['gated']}")
        gate(
            f"rep{rep}.sm90_real_kernel",
            r["capability"] == [9, 0] and r.get("kernel_section_ran") and not r.get("kernel_stub"),
        )
        names = {c["name"] for c in r["checks"]}
        gate(
            f"rep{rep}.has_all_reference_checks",
            set(ref["gated_check_names"]) <= names,
            f"missing {sorted(set(ref['gated_check_names']) - names)[:3]}",
        )
        k = [c for c in r["checks"] if c["name"].startswith("kernel.deterministic")]
        gate(
            f"rep{rep}.kernel_deterministic",
            bool(k) and all(c["pass"] for c in k),
            f"{len(k)} shapes",
        )
        q = [c for c in r["checks"] if c["name"].startswith("quant.")]
        gate(
            f"rep{rep}.quantisers_bitwise",
            bool(q) and all(c["pass"] for c in q),
            f"{len(q)} checks",
        )
    if all(reps):
        a0 = {c["name"]: c["pass"] for c in reps[0]["checks"]}
        a1 = {c["name"]: c["pass"] for c in reps[1]["checks"]}
        gate("repeats.same_check_verdicts", a0 == a1)
        gate("repeats.same_kernel_numbers", reps[0].get("kernel") == reps[1].get("kernel"))
        r = reps[0]
        for shape, v in (r.get("kernel") or {}).items():
            print(
                f"NOTE kernel {shape}: sage rel_l2 {v['sage_rel_l2']:.4g}, quantisation-only "
                f"{v['quantisation_only_rel_l2']:.4g}, "
                f"sage vs quantised {v['sage_vs_quantised_rel_l2']:.4g}"
            )
        for shape, v in (r.get("baseline") or {}).items():
            print(
                f"NOTE baseline {shape}: flash_attn bf16 rel_l2 {v['flash_attn_bf16_rel_l2']:.4g}"
            )
        for c in r["checks"]:
            if c["name"].startswith(("kernel.invariance", "sharing.k_row", "sharing.two_images")):
                word = ("invariant", "NOT invariant")[not c["pass"]]
                if c["name"].startswith("sharing."):
                    word = ("holds", "does not hold")[not c["pass"]]
                print(f"NOTE {c['name']}: {word}")
    print(f"STAGE g0 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
