"""Verdict of one arm of the smoke (TRUSTED / NOT_TRUSTED), from its run directory.

Every arm: all updates (T19S_UPDATES) completed, the pinned revisions, this package's RL-Kernel tree
and AReaL checkout in the driver, in Ray's workers and in every process seen while it ran, a
checkpoint, and no non-finite log-probability. Then:

  B0  the fused-RoPE check held on all four actor ranks;
  B1  the strict gate passed, with same-version tokens both before and after a weight update, and
      every worker ran every group G1-G5 on RL-Kernel;
  B2  every worker ran the selected groups on RL-Kernel and the others natively. Its same-version
      mismatch is reported, not judged: relaxed promises no equality.
  The cached GEMM is on in B1 and B2: every GEMM route line says lt_cache=on, and B1 has one in
      training and in rollout. B0 has none. B1-nocache (re-time package) is B1 with the cache off:
      no route line may say so.

Step times are not judged here.

usage: python t19s_check.py RUN_DIR     (writes RUN_DIR/check.json; exit 0 = TRUSTED)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import relaxed, revisions

UPDATES = int(os.environ.get("T19S_UPDATES", "3"))
FUSED = "native model built with fused RoPE"
CKPT = re.compile(r"^epoch\d+epochstep\d+globalstep(\d+)$")
COUNTS = "compute_logp/consistency/"
ROUTE = "[RL-Kernel][route]"


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fused_ranks(run: Path) -> int:
    """Most fused-RoPE lines in one log, or the logs that have one."""

    per_file = [
        path.read_text(encoding="utf-8", errors="replace").count(FUSED)
        for path in (run / "launch").rglob("*.log")
    ]
    return max([sum(1 for count in per_file if count), *per_file], default=0)


def cache_problems(run: Path, facts: dict) -> list[str]:
    """The GEMM reports its route once per process; it says lt_cache=on only if the op is there."""

    out, seen = [], {}
    for side in ("actor", "rollout"):
        lines = [
            line
            for path in (run / "launch" / "fileroot").rglob(f"{side}.log")
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ROUTE in line and "module=gemm" in line
        ]
        on = sum("lt_cache=on" in line for line in lines)
        seen[side] = {"gemm_route_lines": len(lines), "lt_cache_on": on}
        cached = run.name in ("B1", "B2")
        if cached and (on != len(lines) or (run.name == "B1" and not lines)):
            out.append(f"cached GEMM reported on by {on} of {len(lines)} {side} route lines")
        if not cached and on:
            out.append(f"cached GEMM on in {side}, which this arm does not use")
    facts["gemm_cache"] = seen
    return out


def import_problems(run: Path, facts: dict) -> list[str]:
    out = []
    if not (_json(run / "probe.json") or {}).get("ok"):
        out.append("Ray probe not ok (probe.json)")
    if not (_json(run / "driver-imports.json") or {}).get("ok"):
        out.append("driver imports not ok (driver-imports.json)")
    seen = {"processes": 0, "other": 0, "not_this_run": 0, "roles": set()}
    for path in (run / "snap").glob("node-*.txt"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("pid ") and "run=yes" not in line:
                seen["not_this_run"] += 1
            elif line.startswith("pid "):
                seen["processes"] += 1
                seen["roles"].add(path.stem)
                seen["other"] += "=other" in line
    facts["snapshots"] = {**seen, "roles": sorted(seen["roles"])}
    if len(seen["roles"]) != 2:
        out.append("no process snapshot from both nodes")
    if seen["other"]:
        out.append(f"{seen['other']} process lines with another areal or rl_engine (snap/)")
    return out


def same_version_rows(run: Path) -> list[dict]:
    path = run / "launch" / "stats.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        stats = json.loads(line)["stats"]
        rows.append(
            {
                "tokens": stats.get(f"{COUNTS}n_same_version_tokens"),
                "mismatch": stats.get(f"{COUNTS}same_version_mismatch_tokens"),
                "nonfinite": stats.get(f"{COUNTS}nonfinite_tokens"),
            }
        )
    return rows


def group_problems(run: Path, arm: str, facts: dict) -> list[str]:
    if arm == "B2":
        evidence = _json(run / relaxed.EVIDENCE_FILE)
        if evidence is None:
            return [f"{relaxed.EVIDENCE_FILE} missing"]
    else:
        readbacks, unreadable = relaxed.read_readbacks(run / relaxed.READBACK_DIR)
        evidence = relaxed.evidence_from_readbacks(
            {f"G{n}": relaxed.RL_KERNEL for n in range(1, 6)},
            readbacks,
            expected_workers=relaxed._expected_workers(run),
            unreadable=unreadable,
        )
    facts["groups"] = {
        name: {
            "requested": entry["requested"],
            **{side: entry[side]["backends"] for side in relaxed.SIDES},
        }
        for name, entry in evidence["groups"].items()
    }
    facts["group_status"] = evidence["status"]
    if evidence["status"] == "as_preset":
        return []
    return [f"groups {evidence['status']}: {evidence['reasons'] + evidence['evidence_missing']}"]


def check(run: Path, pins: dict | None) -> dict:
    problems: list[str] = []
    record = _json(run / "run_record.json") or {}
    arm = (_json(run / "arm.json") or {}).get("name")
    facts: dict = {"arm": arm, "status": record.get("status")}
    facts["updates"] = f"{record.get('steps_completed')}/{record.get('steps_planned')}"
    if record.get("status") != "completed" or record.get("steps_completed") != UPDATES:
        problems.append(f"run {record.get('status')}, updates {facts['updates']}")
    if arm != run.name.partition("-")[0]:
        problems.append(f"arm.json says {arm}")
    exit_file = run / "driver-exit.txt"
    facts["driver"] = exit_file.read_text(encoding="utf-8").strip() if exit_file.is_file() else None
    if not (facts["driver"] or "").startswith("driver_exit=0 "):
        problems.append(f"driver: {facts['driver']}")
    if (run / "STOP.txt").is_file():
        problems.append((run / "STOP.txt").read_text(encoding="utf-8").strip())
    problems += import_problems(run, facts)
    problems += cache_problems(run, facts)
    snap = _json(run / "revisions.json")
    if pins is None or snap is None:
        problems.append("pins.json or revisions.json missing")
    else:
        problems += [f"revision {line}" for line in revisions.check(pins, snap)]
    saved = [
        path.name
        for path in (run / "launch" / "fileroot").rglob("epoch*globalstep*")
        if CKPT.match(path.name) and (path / "config.json").is_file()
    ]
    facts["checkpoints"] = len(saved)
    if not saved:
        problems.append("no HF checkpoint")

    rows = same_version_rows(run)
    facts["same_version"] = rows
    if len(rows) != UPDATES or any(value is None for row in rows for value in row.values()):
        problems.append("same-version counts missing for an update")
    elif any(row["nonfinite"] for row in rows):
        problems.append("non-finite log-probability differences")

    ranks = fused_ranks(run)
    facts["fused_rope_ranks"] = ranks
    if arm == "B0":
        if ranks < 4:
            problems.append(f"fused RoPE confirmed on {ranks} of 4 actor ranks")
    else:
        if ranks:
            problems.append("fused-RoPE line in an arm that runs RL-Kernel's RoPE")
        problems += group_problems(run, arm, facts)
        matched = _json(run / "matching.json")
        if matched is None:
            problems.append("matching.json missing")
        elif matched["unexpected_differences"]:
            keys = [diff["key"] for diff in matched["unexpected_differences"]]
            problems.append(f"not matched to B0: {keys}")
    if arm == "B1":
        gate = _json(run / "consistency.json") or {}
        facts["strict_gate"] = {"verdict": gate.get("verdict"), "problems": gate.get("problems")}
        if gate.get("verdict") != "PASS" or gate.get("expect") != "strict":
            problems.append(f"strict gate {gate.get('verdict')}: {gate.get('problems')}")
        if not (rows and rows[0]["tokens"] and any(row["tokens"] for row in rows[1:])):
            problems.append("no same-version tokens before and after a weight update")
    return {
        "verdict": "NOT_TRUSTED" if problems else "TRUSTED",
        "problems": problems,
        "facts": facts,
    }


def main() -> int:
    run = Path(sys.argv[1])
    result = check(run, _json(Path(os.environ["T19S_OUT"]) / "pins.json"))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (run / "check.json").write_text(text, encoding="utf-8")
    print(result["verdict"], result["problems"])
    return 0 if result["verdict"] == "TRUSTED" else 1


if __name__ == "__main__":
    sys.exit(main())
