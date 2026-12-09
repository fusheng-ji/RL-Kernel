"""T19 collector: every grid's checks, its refusal codes and the canonical run it compared against.

Usage: collect.py <OUT> <reference/b200>. Writes <OUT>/collect.json and prints one line per grid and
fixture. Exit 0 when every gate below holds, else 1.

Gates:
- every grid in grids.txt exited 0 and wrote summary.json with ``ok`` true;
- each accepted fixture: ``ok`` true, every rank's flags true, no first drift;
- each refused fixture: the refusal codes are the ones B200 recorded for the same grid;
- the canonical Grid(1, 1) run is repeatable across jobs: each accepted grid's
  ``<fixture>.records.json`` (written by rank 0; equal to the canonical records when the grid
  passes) is the same file in every grid.

Reported, not gated: TP8 across the two nodes (B200 ran TP8 inside one node only), seconds,
peak memory.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def codes(fixture: dict) -> list[str]:
    refusals = (fixture.get("geometry") or {}).get("refusals") or fixture.get("refusals") or []
    return sorted({r["code"] if isinstance(r, dict) else str(r) for r in refusals})


def main() -> int:
    out, ref = Path(sys.argv[1]), Path(sys.argv[2])
    exits = {}
    for line in (out / "grids.txt").read_text().splitlines():
        name, rest = line.split(" ", 1)
        exits[name] = rest
    rows, gates, records = [], {}, {}
    for name, rest in exits.items():
        summary_path = out / "grids" / name / "summary.json"
        exit_ok = rest.startswith("exit=0")
        if not summary_path.exists():
            gates[f"{name}: summary.json"] = False
            gates[f"{name}: exit 0"] = exit_ok
            continue
        s = json.loads(summary_path.read_text())
        b200_path = ref / name / "summary.json"
        b200 = json.loads(b200_path.read_text()) if b200_path.exists() else None
        gates[f"{name}: exit 0"] = exit_ok
        gates[f"{name}: ok"] = bool(s.get("ok"))
        for fx, f in s["fixtures"].items():
            accepted = bool(f.get("accepted", not codes(f)))
            row = {
                "grid": name,
                "fixture": fx,
                "accepted": accepted,
                "codes": codes(f),
                "ok": f.get("ok"),
                "canonical_seconds": f.get("canonical_seconds"),
                "grid_seconds": f.get("grid_seconds"),
                "grid_peak_memory_gib": f.get("grid_peak_memory_gib"),
                "collective_bytes": s.get("grid", {}).get("collective_bytes"),
            }
            if accepted:
                per_rank = f.get("per_rank") or []
                row["rank_checks"] = sum(len(r) for r in per_rank)
                row["rank_checks_true"] = sum(sum(bool(v) for v in r.values()) for r in per_rank)
                gates[f"{name}/{fx}: every rank check true"] = (
                    bool(per_rank) and row["rank_checks"] == row["rank_checks_true"]
                )
                gates[f"{name}/{fx}: no drift"] = (
                    f.get("step0_first_drift") is None and f.get("first_record_drift") is None
                )
                rec = out / "grids" / name / f"{fx}.records.json"
                if rec.exists():
                    records.setdefault(fx, {})[name] = hashlib.sha256(rec.read_bytes()).hexdigest()
            if b200 is not None and fx in b200.get("fixtures", {}):
                want = b200["fixtures"][fx]
                want_accepted = bool(want.get("accepted", not codes(want)))
                row["b200_accepted"], row["b200_codes"] = want_accepted, codes(want)
                gates[f"{name}/{fx}: same decision as B200"] = (accepted, codes(f)) == (
                    want_accepted,
                    codes(want),
                )
            rows.append(row)
    for fx, by_grid in records.items():
        gates[f"canonical records of {fx} equal in all {len(by_grid)} accepted grids"] = (
            len(set(by_grid.values())) == 1
        )
    ok = bool(gates) and all(gates.values())
    result = {"ok": ok, "gates": gates, "rows": rows, "records_sha256": records}
    (out / "collect.json").write_text(json.dumps(result, indent=1) + "\n")
    for r in rows:
        verdict = "accepted" if r["accepted"] else "refused " + ",".join(r["codes"])
        print(
            f"{r['grid']:18s} {r['fixture']:16s} {verdict:28s} ok={r['ok']} "
            f"checks={r.get('rank_checks_true', '-')}/{r.get('rank_checks', '-')} "
            f"canonical={r['canonical_seconds']} grid={r['grid_seconds']} "
            f"peak={r['grid_peak_memory_gib']}"
        )
    for k, v in gates.items():
        if not v:
            print("FALSE:", k)
    print("ok", ok, f"({sum(gates.values())}/{len(gates)} gates true)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
