"""Read ``<OUT>`` and say what this GPU answered: ``python check.py <OUT>``.

Writes ``<OUT>/summary.json`` and prints it as a table beside the B200 reference. A gate it
cannot read is reported as ``missing``, never as a pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BITWISE_ARMS = ("batched_forced", "batched_free_running", "no_record")


def load(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def verdicts(report: Any) -> dict[str, str]:
    """The arms of one trajectory report, as verdict strings."""

    if not isinstance(report, dict):
        return {}
    out = {"repeat": report.get("repeat", {}).get("verdict", "missing")}
    for arm, result in (report.get("arms") or {}).items():
        out[arm] = result.get("verdict", "missing")
    bf16 = (report.get("bf16_arm") or {}).get("batched_forced") or {}
    if bf16:
        divergence = bf16.get("first_divergence") or {}
        out["unquantized_bf16"] = f"{bf16.get('verdict')} {divergence.get('rel_l2', '')}".strip()
    swap = report.get("swap") or {}
    out["replaced"] = str(swap.get("replaced_count", "missing"))
    out["rows"] = str(report.get("packed_rows_per_sample", "missing"))
    return out


def main() -> None:
    out = Path(sys.argv[1])
    reference = load(HERE / "reference" / "b200-summary.json") or {}
    summary: dict[str, Any] = {"exit_codes": {}, "stages": {}}

    for tsv in sorted((out / "rc").glob("*.tsv")):
        rows = [line.split("\t") for line in tsv.read_text().splitlines() if line.strip()]
        summary["exit_codes"][tsv.stem] = {name: int(rc) for name, rc, *_ in rows}

    summary["environment"] = load(out / "build" / "environment.json")
    backend = load(out / "ops" / "backend.log")
    if backend is None and (out / "ops" / "backend.log").exists():
        backend = {"raw": (out / "ops" / "backend.log").read_text().strip()[-400:]}
    summary["backend"] = backend

    probe = load(out / "probe" / "probe.json") or {}
    summary["stages"]["probe"] = {
        "batch_question": {
            rows: sorted(
                k for k, v in (entry.get("ops") or {}).items() if not v.get("bitwise", True)
            )
            for rows, entry in (probe.get("rows") or {}).items()
        },
        "not_row_invariant": {
            shape: sorted(int(m) for m, v in table.items() if not v.get("bitwise", True))
            for shape, table in (probe.get("row_subset") or {}).items()
        },
    }

    traj: dict[str, Any] = {}
    for name, path in (
        ("default-fixture", out / "traj" / "fixture" / "report.json"),
        ("default-medium", out / "traj" / "medium" / "report.json"),
        ("no-refiner-medium", out / "traj" / "no-refiner" / "report.json"),
    ):
        traj[name] = verdicts(load(path)) or "missing"
    for preset in ("fixture", "medium"):
        divergence = load(out / "traj" / f"divergence-{preset}.json")
        traj[f"first-divergence-{preset}"] = (divergence or {}).get("first_divergence") or "missing"
    traj["logprob_kl"] = "present" if (out / "traj" / "logprob-kl.json").exists() else "missing"
    summary["stages"]["traj"] = traj

    bench = load(out / "bench" / "bench.json") or {}
    summary["stages"]["bench"] = {
        shape: {arm: row.get("ms") for arm, row in arms.items() if isinstance(row, dict)}
        for shape, arms in bench.items()
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    print("== gates ==")
    name = (summary.get("backend") or {}).get("backend", "missing")
    print(f"backend                         {name}   (B200 reference: deepgemm_sm100)")
    for key, arms in traj.items():
        if key.startswith("first-divergence"):
            where = arms if isinstance(arms, str) else arms.get("module", "none")
            index = "" if isinstance(arms, str) else f" (module {arms.get('index')})"
            print(f"{key:<32}{where}{index}")
        elif isinstance(arms, dict):
            bitwise = [a for a in BITWISE_ARMS if arms.get(a) == "pass"]
            print(
                f"{key:<32}{len(bitwise)}/3 bitwise, repeat {arms.get('repeat')}, "
                f"altered {arms.get('altered_scale')}, unquantized {arms.get('unquantized_bf16')}"
                f"  [{arms.get('replaced')} linears, {arms.get('rows')} rows]"
            )
        else:
            print(f"{key:<32}{arms}")
    print("\n== row-subset window (the measurement, not a gate) ==")
    expected = (reference.get("stages", {}).get("probe", {}) or {}).get("not_row_invariant", {})
    for shape, broken in summary["stages"]["probe"]["not_row_invariant"].items():
        print(f"{shape:<28}{broken}   (B200: {expected.get(shape, 'n/a')})")
    print("\n== batch question (expected: nothing fails) ==")
    for rows, failing in summary["stages"]["probe"]["batch_question"].items():
        print(f"{rows + ' rows':<28}{failing or 'none'}")
    print(f"\nwrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
