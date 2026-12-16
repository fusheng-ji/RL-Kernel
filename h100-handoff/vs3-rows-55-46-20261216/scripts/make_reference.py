"""Build reference/b200-reference.json from B200 runs of this package (counts, names, context numbers).

    python make_reference.py g55s=<run dir> g55=<run dir> g46=<run dir> > ../reference/b200-reference.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ARMS = {
    "g55s": ("native", "rlkernel", "rlkernel-shadow"),
    "g55": ("native", "rlkernel", "rlkernel-shadow"),
    "g46": ("native", "golden", "sage_ref", "sage_ref_shadow"),
}


def g3(x: float) -> float:
    return float(f"{x:.3g}")


def one(stage: str, run: Path) -> dict[str, Any]:
    rep_name = "ablation_report.json" if stage == "g46" else "e2e_report.json"
    rep = json.loads((run / "out" / rep_name).read_text())
    nat = json.loads((run / "out" / "native" / "rep0" / "native_report.json").read_text())
    per_rank, patched = {}, []
    for arm in ARMS[stage]:
        r = json.loads((run / "out" / arm / "rep0" / "native_report.json").read_text())
        if "attention_calls_per_rank" in r["arm"]:
            per_rank[arm] = r["arm"]["attention_calls_per_rank"]
        if r["arm"].get("patched"):
            patched = r["arm"]["patched"]
    cons = rep.get("consistency_per_engine_call") or rep["attention_distance_sage_ref_to_native"]
    ctx: dict[str, Any] = {
        "worst_rel_l2": g3(max(c["max_rel_l2"] for c in cons)),
        "worst_max_abs": g3(max(c["max_abs"] for c in cons)),
        "min_equal_fraction": g3(min(c["mean_equal_fraction"] for c in cons)),
    }
    if stage == "g46":
        ctx["drift"] = {
            k: {
                "backbone_mean_rel_l2": g3(v["backbone"]["rel_l2"]["mean"]),
                "refiner_mean_rel_l2": g3(v["refiner"]["rel_l2"]["mean"]),
                "min_psnr_db": g3(v["decode"]["min_psnr_db"]),
            }
            for k, v in rep["drift_vs_golden"].items()
        }
    else:
        ctx["ratio_p50"] = {k: g3(v["ratio_p50"]) for k, v in rep["latency_steady_seconds"].items()}
        ctx["throughput"] = {k: g3(v["video_seconds_per_second"]) for k, v in rep["throughput"].items()}
        d = rep["first_ledger_divergence"]
        ctx["first_divergence"] = [d["rank"], d["chunk"], d["name"]]
    return {
        "check_names": [c["name"] for c in rep["checks"]],
        "calls": {k: nat["outputs"][k]["calls"] for k in ("backbone", "refiner", "decode")},
        "attention_calls_per_rank": per_rank,
        "patched": patched,
        "engine_calls_compared": len(cons),
        "attention_path": rep["env"]["attention_path"],
        "context": ctx,
    }


def main() -> int:
    out: dict[str, Any] = {
        "_note": "B200 results of PR #1182 (rows 55 and 46, head fad155935), four B200, torch 2.11.0+cu130 "
        "(the released engine's env). Counts, check names and structural lists are compared; the 'context' "
        "numbers are printed next to the H100 ones and never gated. Digests are not recorded.",
        "stages": {},
    }
    for arg in sys.argv[1:]:
        stage, _, path = arg.partition("=")
        out["stages"][stage] = one(stage, Path(path))
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
