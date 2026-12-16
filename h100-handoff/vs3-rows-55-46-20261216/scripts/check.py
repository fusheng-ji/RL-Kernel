"""Verdict for the RFC #1015 (Vidu S3) rows 55 / 46 H100 handoff.

    python check.py g55s|g55|g46 <run dir> --reference <b200-reference.json>

Prints one line per fact and a final ``STAGE <s> PASS|FAIL``. Gated: the gate process exits 0 and
writes its report; every check of the report passes, except that the native engine repeating
bitwise (``native_repeats_bitwise``) is REPORTED, not gated, because the Hopper native kernel
(SageAttention) is not claimed deterministic by the released engine; every rank issued RL-Kernel
attention calls; call counts per role equal the B200 reference. Reported, never gated: the
attention path, attention-level and trajectory drift, latency and throughput, the first differing
ledger entry. A different count or check list than B200 is a FINDING, not a pass. H100 digests and
drift magnitudes are never compared with B200: the B200 values are printed next to them for context.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPORTED_ONLY = {"native_repeats_bitwise"}
ARMS = {
    "g55s": ("native", "rlkernel", "rlkernel-shadow"),
    "g55": ("native", "rlkernel", "rlkernel-shadow"),
    "g46": ("native", "golden", "sage_ref", "sage_ref_shadow"),
}
REPORT = {"g55s": "e2e_report.json", "g55": "e2e_report.json", "g46": "ablation_report.json"}


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def f(x: Any, nd: int = 3) -> str:
    return f"{x:.{nd}g}" if isinstance(x, (int, float)) else str(x)


def coverage(run: Path, stage: str, ref: dict[str, Any], rep: dict[str, Any], lines: list[str]) -> None:
    find: list[str] = []
    for arm in ARMS[stage]:
        nr = load(run / "out" / arm / "rep0" / "native_report.json")
        if nr is None:
            find.append(f"{arm}: native_report.json missing")
            continue
        calls = {k: nr["outputs"][k]["calls"] for k in ("backbone", "refiner", "decode")}
        if calls != ref["calls"]:
            find.append(f"{arm}: calls {calls} vs B200 {ref['calls']}")
        if not nr["finite"]:
            find.append(f"{arm}: non-finite output")
        pc = nr["arm"].get("attention_calls_per_rank")
        if pc is not None and pc != ref["attention_calls_per_rank"].get(arm, pc):
            find.append(f"{arm}: attention calls per rank {pc} vs B200 {ref['attention_calls_per_rank'][arm]}")
        if arm.endswith("shadow") and nr["arm"].get("patched") != ref["patched"]:
            find.append(f"{arm}: patched {nr['arm'].get('patched')} vs B200 {ref['patched']}")
    names = [c["name"] for c in rep["checks"]]
    if names != ref["check_names"]:
        find.append(f"check names differ: {sorted(set(names) ^ set(ref['check_names']))}")
    cons = rep.get("consistency_per_engine_call") or rep.get("attention_distance_sage_ref_to_native") or []
    if len(cons) != ref["engine_calls_compared"]:
        find.append(f"engine calls compared {len(cons)} vs B200 {ref['engine_calls_compared']}")
    for x in find:
        lines.append(f"  FINDING: {x}")


def context(stage: str, rep: dict[str, Any], ref: dict[str, Any], lines: list[str]) -> None:
    env = rep["env"]
    lines.append(
        f"device {env['gpu']} cc {env['capability']}; native attention: {env['attention_path']} "
        f"(B200 {ref['attention_path']})"
    )
    b = ref["context"]
    cons = rep.get("consistency_per_engine_call") or rep.get("attention_distance_sage_ref_to_native") or []
    if cons:
        lines.append(
            f"attention distance to the native kernel, worst of {len(cons)} engine calls: rel L2 "
            f"{f(max(c['max_rel_l2'] for c in cons))}, max abs {f(max(c['max_abs'] for c in cons))}, min bitwise-equal "
            f"fraction {f(min(c['mean_equal_fraction'] for c in cons))} (B200 {b['worst_rel_l2']}, {b['worst_max_abs']}, {b['min_equal_fraction']})"
        )
    if stage in ("g55s", "g55"):
        lat = rep["latency_steady_seconds"]
        for role in ("backbone", "refiner", "decode"):
            r = lat[role]
            lines.append(
                f"  steady {role} p50 native {f(r['native_p50'])} s, RL-Kernel {f(r['rlkernel_p50'])} s "
                f"(x{f(r['ratio_p50'])}; B200 x{b['ratio_p50'][role]})"
            )
        th = rep["throughput"]
        lines.append(
            f"  backbone throughput native {f(th['native']['video_seconds_per_second'])}, RL-Kernel "
            f"{f(th['rlkernel']['video_seconds_per_second'])} video s per s (B200 {b['throughput']})"
        )
        d = rep.get("first_ledger_divergence")
        lines.append(f"  first differing ledger entry: {d and (d['rank'], d['chunk'], d['name'])} (B200 {b['first_divergence']})")
    else:
        for key in ("native_vs_golden", "sage_ref_vs_golden"):
            v = rep["drift_vs_golden"][key]
            lines.append(
                f"  {key}: backbone rel L2 mean {f(v['backbone']['rel_l2']['mean'])} / max {f(v['backbone']['rel_l2']['max'])}; "
                f"refiner mean {f(v['refiner']['rel_l2']['mean'])} / max {f(v['refiner']['rel_l2']['max'])}; "
                f"min PSNR {f(v['decode']['min_psnr_db'])} dB (B200 {b['drift'][key]})"
            )
        lat = rep["latency_steady_seconds"]
        lines.append("  steady backbone p50 " + ", ".join(f"{k} {f(v['backbone_p50_seconds'])} s" for k, v in lat.items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=tuple(ARMS))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())["stages"][args.stage]
    run = args.run
    lines: list[str] = []
    ok = False
    try:
        rc = "gate rc=0" in (run / "rc.txt").read_text() if (run / "rc.txt").exists() else False
        rep = load(run / "out" / REPORT[args.stage])
        lines.append(f"gate process {'PASS' if rc else 'FAIL (rc not 0; see gate.log)'}")
        if rep is None:
            lines.append(f"FAIL: out/{REPORT[args.stage]} missing")
        else:
            gated = [c for c in rep["checks"] if c["name"] not in REPORTED_ONLY]
            bad = [c["name"] for c in gated if not c["pass"]]
            for c in rep["checks"]:
                tag = "reported" if c["name"] in REPORTED_ONLY else ("PASS" if c["pass"] else "FAIL")
                lines.append(f"  [{tag}] {c['name']}" + ("" if c["pass"] or c["name"] not in REPORTED_ONLY else " (False: a finding about the native engine)"))
            ok = rc and not bad and bool(gated)
            context(args.stage, rep, ref, lines)
            coverage(run, args.stage, ref, rep, lines)
            lines.append("digests and drift magnitudes are not compared with B200")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        lines.append(f"FAIL: could not read the results ({type(exc).__name__}: {exc})")
        ok = False
    for line in lines:
        print(line)
    print(f"STAGE {args.stage} {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
