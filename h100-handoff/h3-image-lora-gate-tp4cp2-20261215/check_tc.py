"""Gate check of TC (#882, TP4 x CP2 ring on two nodes). Standard library only.

usage: python check_tc.py <OUT>/TC <HANDOFF>/results/LG <this dir>/reference
Prints one line per gate (PASS / FAIL) and the reported values; exits 0 only when every gate passes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FLAGS = (
    "finite",
    "nonzero",
    "base_frozen",
    "head_is_step",
    "train_equals_rollout",
    "same_plan_on_every_rank",
    "gradients_equal_canonical",
    "velocity_equals_canonical",
)
STEPS = {"t2i_upscaled": ["0", "1", "2", "3", "4", "5"], "edit_two_refs": ["0", "5"]}
SM90_ROWS = ("o_gemm", "gate_up_gemm", "down_gemm")
LG_CANONICAL_SHA256 = "29a48f05579bc55042ef05204c6d9899c89fcb8a069c92a80aecf2d695e48284"


def _exits(out: Path) -> dict[str, int]:
    found: dict[str, int] = {}
    path = out / "exits.txt"
    for line in path.read_text().splitlines() if path.exists() else []:
        name, _, code = line.rpartition(" exit=")
        found[name] = int(code)
    return found


def _grid(out: Path, run: str, lg_env: dict) -> tuple[list[tuple[str, bool, str]], list[str]]:
    gates: list[tuple[str, bool, str]] = []
    report: list[str] = []
    path = out / run / "summary.json"
    if not path.exists():
        return [(f"{run}: summary.json written", False, "missing")], report
    s = json.loads(path.read_text())
    gates.append((f"{run}: ok", s.get("ok") is True, str(s.get("ok"))))
    grid = s.get("grid", {})
    gates.append(
        (
            f"{run}: grid tp4 cp2 ring",
            (grid.get("tp"), grid.get("cp"), grid.get("cp_mode")) == (4, 2, "ring"),
            str(grid),
        )
    )
    checks, false, differ = 0, [], []
    for fixture, ks in STEPS.items():
        rows = s.get("fixtures", {}).get(fixture, {}).get("steps", {})
        for k in ks:
            row = rows.get(k)
            if row is None:
                false.append(f"{fixture}.{k} missing")
                continue
            if row.get("first_differing"):
                differ.append(f"{fixture}.{k}: {row['first_differing']}")
            if row.get("gradients") != 671 or row.get("not_finite") or row.get("zero"):
                false.append(f"{fixture}.{k} gradients {row.get('gradients')}")
            per_rank = row.get("per_rank", [])
            if len(per_rank) != 8:
                false.append(f"{fixture}.{k} ranks {len(per_rank)}")
            for r, flags in enumerate(per_rank):
                for f in FLAGS:
                    checks += 1
                    if flags.get(f) is not True:
                        false.append(f"{fixture}.{k} rank {r} {f}")
            report.append(
                f"{run}: {fixture}.{k} seconds {row.get('seconds')}"
                f" peak_gib(rank 0) {row.get('peak_memory_gib')}"
            )
    gates.append(
        (
            f"{run}: 8 steps x 8 ranks x 8 flags = 512 rank checks true",
            checks == 512 and not false,
            f"{checks} checks, false: {false[:6]}",
        )
    )
    gates.append((f"{run}: first_differing empty", not differ, "; ".join(differ[:4])))
    env = {k: v for k, v in s.get("environment", {}).items() if k != "world_size"}
    lg = {k: v for k, v in lg_env.items() if k != "world_size"}
    gates.append((f"{run}: environment equals LG's (but world_size)", env == lg, json.dumps(env)))
    kernels = json.dumps((s.get("readback") or {}).get("kernels", {}))
    report.append(
        f"{run}: SM90 rows in readback.kernels: "
        + ", ".join(f"{n}={n in kernels}" for n in SM90_ROWS)
    )
    report.append(
        f"{run}: tp_collective {json.dumps((s.get('readback') or {}).get('tp_collective'))}"
    )
    report.append(f"{run}: load_seconds {s.get('load_seconds')}")
    return gates, report


def main() -> int:
    out, lg, ref = (Path(a) for a in sys.argv[1:4])
    gates: list[tuple[str, bool, str]] = []
    report: list[str] = []
    exits = _exits(out)
    lg_env = json.loads((lg / "canonical" / "summary.json").read_text())["environment"]

    gates.append(("build exit=0", exits.get("build") == 0, str(exits.get("build"))))
    ext = (out / "ext.txt").read_text().split("\n") if (out / "ext.txt").exists() else []
    ext = [x for x in ext if x.strip()]
    gates.append(
        (
            "ext.txt: both nodes 'True h3-cuda-strict-v1 3.7.1'",
            [x.split(" ", 1)[1] for x in ext] == ["True h3-cuda-strict-v1 3.7.1"] * 2,
            " | ".join(ext),
        )
    )
    for name in ("status-before.txt", "status-after.txt"):
        p = out / name
        gates.append(
            (
                f"{name} empty",
                p.exists() and not p.read_text().strip(),
                "missing" if not p.exists() else "",
            )
        )
    layout = (out / "layout.txt").read_text().split("\n") if (out / "layout.txt").exists() else []
    want = [f"{r} {r // 4} {r % 4} 0,1,2,3" for r in range(8)]
    gates.append(
        (
            "layout.txt: ranks 0-3 node 0, 4-7 node 1, local = rank % 4",
            [x for x in layout if x] == want,
            "",
        )
    )
    sha = (
        (out / "canonical-used.sha256").read_text().strip()
        if (out / "canonical-used.sha256").exists()
        else ""
    )
    gates.append(
        ("canonical used = LG's canonical.json (sha256)", sha == LG_CANONICAL_SHA256, sha[:16])
    )
    gates.append(("capture exit=0", exits.get("capture") == 0, str(exits.get("capture"))))
    for f in STEPS:
        mine = out / "inputs" / f"{f}.inputs.json"
        same = mine.exists() and json.loads(mine.read_text()) == json.loads(
            (lg / "inputs" / f"{f}.inputs.json").read_text()
        )
        gates.append((f"inputs/{f}.inputs.json equals LG's", same, ""))
    gates.append(
        ("tp4-cp2-ring exit=0", exits.get("tp4-cp2-ring") == 0, str(exits.get("tp4-cp2-ring")))
    )
    g, r = _grid(out, "tp4-cp2-ring", lg_env)
    gates += g
    report += r
    if "tp4-cp2-ring-fresh" in exits or "canonical-fresh" in exits:
        report.append(
            f"fallback: canonical-fresh exit={exits.get('canonical-fresh')} "
            f"tp4-cp2-ring-fresh exit={exits.get('tp4-cp2-ring-fresh')}"
        )
        if (out / "tp4-cp2-ring-fresh" / "summary.json").exists():
            g, r = _grid(out, "tp4-cp2-ring-fresh", lg_env)
            report += [
                f"fallback gate {'PASS' if ok else 'FAIL'}  {name}  {detail}"
                for name, ok, detail in g
            ] + r

    b200 = json.loads((ref / "b200" / "tp4-cp2-ring" / "summary.json").read_text())
    for fixture in STEPS:
        row = b200["fixtures"][fixture]["steps"]["5"]
        report.append(
            f"B200 tp4-cp2-ring {fixture}.5 seconds {row['seconds']}"
            f" peak_gib {row['peak_memory_gib']}"
        )

    for name, ok, detail in gates:
        print(
            f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else "")
        )
    print()
    print("\n".join(report))
    return 0 if all(ok for _, ok, _ in gates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
