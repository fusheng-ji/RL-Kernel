"""Summarize the PR #548 FP32 rerun with the proposed compare_fixed (0f2cc3e05).

Usage:
    python summarize_rerun.py <out dir> <step3 results>
        writes SUMMARY.md and summary.json into <out dir>; exit 0 when every expected rerun
        comparison was written, 1 otherwise.
    python summarize_rerun.py --selftest

The 12 FP32 comparisons come from <out dir> (the proposed code). The 6 BF16 comparisons are
carried over from step 3: the proposed rules apply to FP32 pairs only. For each rerun comparison
it also checks that every tensor's max_abs error equals the step-6 one (same inputs).
Only the standard library is used.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ENGINES = ("megatron", "deepspeed")
ROLES = ("actor", "critic")


def tp_sizes(engine, precision, role):
    """Same rule as tools/validation/models/qwen3_ppo/fixed_matrix.sh."""
    if (precision, role) == ("bf16", "actor") or (engine, precision) == ("deepspeed", "bf16"):
        return (4,)
    return (2, 4)


def names(precision):
    """Return ``(name, step-3 comparison path relative to <step3 results>)`` in matrix order."""
    out = []
    for engine in ENGINES:
        for role in ROLES:
            sizes = tp_sizes(engine, precision, role)
            for tp in sizes:
                name = f"{engine}-{precision}-{role}-tp{tp}"
                out.append((name, f"{name}/comparison.json"))
            if sizes == (2, 4):
                name = f"{engine}-{precision}-{role}-tp-comparison"
                out.append((name, f"{name}.json"))
    return out


def fmt(x, spec):
    """Format ``x`` with ``spec``, or ``?`` when it is missing."""
    return "?" if x is None else format(x, spec)


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def summarize(out_dir, results):
    out_dir, results = Path(out_dir), Path(results)
    rows, complete = [], True
    for name, rel in names("fp32"):
        new, old = load(out_dir / f"{name}.json"), load(results / rel)
        rc = (
            (out_dir / f"{name}.rc").read_text().strip()
            if (out_dir / f"{name}.rc").exists()
            else None
        )
        if new is None or "status" not in new:
            complete = False
            rows.append(dict(name=name, precision="fp32", source="rerun", verdict="ERROR", rc=rc))
            continue
        same = None
        if old is not None:
            same = new["errors"].keys() == old["errors"].keys() and all(
                new["errors"][n]["max_abs"] == old["errors"][n]["max_abs"] for n in new["errors"]
            )
        updates = new.get("explained_updates", {})
        scalars = new.get("explained_scalars", {})
        rows.append(
            dict(
                name=name,
                precision="fp32",
                source="rerun",
                verdict="PASS" if new["status"] == "passed" else "FAIL",
                rc=rc,
                step6_status=None if old is None else old.get("status"),
                failures=new.get("failures", []),
                same_errors_as_step6=same,
                explained_updates={
                    n: dict(
                        passed=v.get("passed"),
                        max_tolerance_ratio=v.get("max_tolerance_ratio"),
                        max_residual_ulps=v.get("max_residual_ulps"),
                        ratio_to_bound=v["max_abs"] / v["bound"],
                    )
                    for n, v in updates.items()
                },
                explained_scalars={
                    n: dict(
                        passed=v.get("passed"),
                        ulps=v.get("ulps"),
                        ratio_to_bound=v["max_abs"] / v["bound"],
                    )
                    for n, v in scalars.items()
                },
            )
        )
    for name, rel in names("bf16"):
        old = load(results / rel)
        if old is None or "status" not in old:
            rows.append(dict(name=name, precision="bf16", source="step 6", verdict="MISSING"))
            continue
        rows.append(
            dict(
                name=name,
                precision="bf16",
                source="step 6",
                verdict="PASS" if old["status"] == "passed" else "FAIL",
                failures=old.get("failures", []),
                rule_entries=len(old.get("explained_updates") or {}),
            )
        )
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "FAIL", "ERROR", "MISSING")}
    summary = dict(complete=complete, counts=counts, rows=rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# PR #548 FP32 rerun with the proposed compare_fixed (0f2cc3e05)",
        "",
        f"Comparisons: {len(rows)}; " + ", ".join(f"{k} {v}" for k, v in counts.items() if v),
        "(tiny-GPT is not part of this run: PASS for both engines in step 6, results3).",
        "",
        "| Comparison | Source | Verdict | Step-6 status | Same errors | Failures | Rule entries |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        entries = ""
        if r["source"] == "rerun" and r["verdict"] != "ERROR":
            parts = [
                f"{n.split('/')[-1] if '/update/' not in n else n.split('/update/')[1]} "
                f"tol {fmt(v['max_tolerance_ratio'], '.3f')}"
                for n, v in r["explained_updates"].items()
            ] + [f"{n} {fmt(v['ulps'], '.2f')} ulp" for n, v in r["explained_scalars"].items()]
            entries = "; ".join(parts)
        failures = ", ".join(r.get("failures", [])) or "-"
        lines.append(
            f"| {r['name']} | {r['source']} | {r['verdict']} | {r.get('step6_status', '')} | "
            f"{r.get('same_errors_as_step6', '')} | {failures} | {entries} |"
        )
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if complete else 1


def selftest():
    """Build a fake result tree and check the summary of it."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out, results = tmp / "out", tmp / "results"
        out.mkdir()
        errors = {"0/loss": dict(max_abs=2.0), "0/update/w": dict(max_abs=3.0)}
        for name, rel in names("fp32") + names("bf16"):
            path = results / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(status="failed", errors=errors, failures=["0/loss"])))
        for i, (name, _) in enumerate(names("fp32")):
            if i == 1:
                continue  # one rerun comparison missing
            new = dict(
                status="passed" if i != 2 else "failed",
                errors=errors if i != 3 else {**errors, "0/loss": dict(max_abs=2.5)},
                failures=[] if i != 2 else ["0/update/w"],
                explained_updates={
                    "0/update/w": dict(
                        passed=i != 2,
                        max_tolerance_ratio=None if i == 4 else 0.5,
                        max_residual_ulps=7.0,
                        max_abs=3.0,
                        bound=1.0,
                    )
                },
                explained_scalars={"0/loss": dict(passed=True, ulps=5.0, max_abs=2.0, bound=1.0)},
            )
            (out / f"{name}.json").write_text(json.dumps(new))
            (out / f"{name}.rc").write_text("0\n" if i != 2 else "1\n")
        rc = summarize(out, results)
        s = json.loads((out / "summary.json").read_text())
        rows = {r["name"]: r for r in s["rows"]}
        fp32 = [n for n, _ in names("fp32")]
        checks = [
            ("12 FP32 + 6 BF16 rows", len(s["rows"]) == 18 and len(fp32) == 12),
            (
                "missing rerun is ERROR and run is incomplete",
                rows[fp32[1]]["verdict"] == "ERROR" and rc == 1,
            ),
            ("failed rerun is FAIL", rows[fp32[2]]["verdict"] == "FAIL"),
            ("changed error is flagged", rows[fp32[3]]["same_errors_as_step6"] is False),
            ("unchanged error is not", rows[fp32[0]]["same_errors_as_step6"] is True),
            (
                "BF16 carried over from step 6",
                all(
                    r["source"] == "step 6" and r["verdict"] == "FAIL"
                    for r in s["rows"]
                    if r["precision"] == "bf16"
                ),
            ),
            ("counts", s["counts"] == dict(PASS=10, FAIL=7, ERROR=1, MISSING=0)),
        ]
    ok = True
    for label, passed in checks:
        print(("ok   " if passed else "FAIL ") + label)
        ok &= passed
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    sys.exit(summarize(*sys.argv[1:3]))
