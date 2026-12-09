"""Tables of the task-22 eager-step profile.

Reads $RR_OUT/arms: rank-0 step rows, arm.json and the profile windows.

usage: python3 rr_ep_table.py ARMS_DIR   (plain python3, no torch needed)
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def load_steps(arm_dir: Path, label: str) -> list[dict]:
    path = arm_dir / "steps" / f"steps-{label}-rank0.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open() if line.strip()]
    rows.sort(key=lambda r: r["i"])
    for a, b in zip(rows, rows[1:]):
        a["period_ms"] = (b["t0"] - a["t0"]) * 1e3
    if rows:
        rows[-1]["period_ms"] = None
    for r in rows:
        r["host_ms"] = r["exec_ms"] + (r["sample_ms"] or 0.0)
    return rows


def phase_stats(rows: list[dict]) -> dict:
    out: dict = {"steps": len(rows)}
    for cls, pick in (
        ("mixed", lambda r: not r["decode_only"]),
        ("decode", lambda r: r["decode_only"]),
    ):
        sel = [r for r in rows if pick(r)]
        periods = [r["period_ms"] for r in sel if r["period_ms"] is not None]
        out[cls] = {
            "n": len(sel),
            "tokens_med": med([r["n_tok"] for r in sel]),
            "exec_ms": med([r["exec_ms"] for r in sel]),
            "sample_ms": med([r["sample_ms"] for r in sel]),
            "gpu_ms": med([r.get("gpu_ms") for r in sel]),
            "period_ms": med(periods),
            "period_sum_s": round(sum(periods) / 1e3, 3),
        }
    return out


def main() -> int:
    root = Path(sys.argv[1])
    arms = sorted(p for p in root.iterdir() if (p / "arm.json").exists())
    if not arms:
        print("no arm.json under", root)
        return 1
    data: dict = {}
    cols = ["arm", "phase", "wall s", "steps"]
    for cls in ("mixed", "decode"):
        cols += [f"{cls} steps", f"{cls}: tokens", f"{cls}: exec ms", f"{cls}: sample ms"]
        cols += [f"{cls}: GPU ms", f"{cls}: period ms", f"{cls}: sum s"]
    print("| " + " | ".join(cols) + " |")
    print("|---|---|" + "---:|" * (len(cols) - 2))
    for arm_dir in arms:
        meta = json.loads((arm_dir / "arm.json").read_text())
        for ph in meta["phases"]:
            if ph["kind"] not in ("sync", "async"):
                continue
            s = phase_stats(load_steps(arm_dir, ph["label"]))
            data.setdefault((meta["arm"], ph["kind"]), []).append((ph["wall_s"], s))
            cells = [arm_dir.name, ph["label"], f"{ph['wall_s']:.2f}", s["steps"]]
            for cls in ("mixed", "decode"):
                c = s[cls]
                cells += [c["n"], c["tokens_med"], c["exec_ms"], c["sample_ms"]]
                cells += [c["gpu_ms"], c["period_ms"], c["period_sum_s"]]
            print("| " + " | ".join(str(x) for x in cells) + " |")
    print()
    print("strict vs native (medians over each arm's repeats; x / y = native / strict):")
    print()
    cols = ["workload", "wall s native", "wall s strict", "ratio"]
    cols += ["mixed period ms", "decode period ms", "mixed exec ms", "decode exec ms"]
    cols += ["mixed GPU ms", "decode GPU ms", "mixed steps", "decode steps"]
    print("| " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * (len(cols) - 1))
    for kind in ("sync", "async"):
        n, s = data.get(("native", kind)), data.get(("strict", kind))
        if not n or not s:
            continue

        def m(rows, cls, key):
            return med([x[1][cls][key] for x in rows])

        wn, ws = med([x[0] for x in n]), med([x[0] for x in s])
        cells = [kind, wn, ws, round(ws / wn, 3) if wn else None]
        for key in ("period_ms", "exec_ms", "gpu_ms"):
            for cls in ("mixed", "decode"):
                cells.append(f"{m(n, cls, key)} / {m(s, cls, key)}")
        cells += [m(s, "mixed", "n"), m(s, "decode", "n")]
        print("| " + " | ".join(str(x) for x in cells) + " |")
    print()
    print("Profiles (rank 0; 24 steps from the first mixed step at or after the window start):")
    for arm_dir in arms:
        for kind in ("torch", "cprofile"):
            for meta_path in sorted(arm_dir.glob(f"steps/prof-*/{kind}-meta.json")):
                meta = json.loads(meta_path.read_text())
                where = meta_path.parent.relative_to(root)
                print(f"- {arm_dir.name} {kind}: {where} (first step {meta['first_step']})")
        ops = sorted(arm_dir.glob("steps/prof-*/torch-ops.json"))
        if ops:
            rows = json.loads(ops[0].read_text())["ops"]
            rows.sort(key=lambda r: -r["self_cpu_us"])
            top = ", ".join(
                f"{r['name']} {r['self_cpu_us'] / 1e3:.1f} ms/{r['count']}" for r in rows[:8]
            )
            print(f"  top self CPU over the window: {top}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
