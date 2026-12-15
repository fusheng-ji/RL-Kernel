"""Summarize a report-only step-6 run of the PR #548 Qwen3-8B fixed-rollout qualification.

The verdict of every run and every TP2-vs-TP4 comparison is decided by the FROZEN BOUNDS ONLY: a
comparison passes iff every tensor's ``max_abs`` error is at most its frozen bound. The
explained-update rule (``compare_fixed`` at the PR head, proposed in 40221464 and not yet accepted
by the reviewer) is reported as an extra column and never changes a verdict.

Usage:
    python summarize_report_only.py <result dir> <reference run dir>
        writes summary.md, summary.tsv and summary.json into <result dir>; exit 0.
    python summarize_report_only.py --within-bounds <comparison.json> <bounds.json>
        exit 0 iff every tensor of the comparison is within its frozen bound, 1 otherwise.

Only the standard library is used, so it runs with any Python 3.9+.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ENGINES = ("megatron", "deepspeed")
PRECISIONS = ("fp32", "bf16")
ROLES = ("actor", "critic")


def tp_sizes(engine: str, precision: str, role: str) -> tuple[int, ...]:
    """Same rule as tools/validation/models/qwen3_ppo/fixed_matrix.sh at the PR head."""
    if (precision, role) == ("bf16", "actor") or (engine, precision) == ("deepspeed", "bf16"):
        return (4,)
    return (2, 4)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frozen_verdict(comparison: dict, bounds: dict) -> dict:
    """Judge ``comparison['errors']`` against ``bounds['bounds']`` (max_abs), nothing else."""
    errors, limits = comparison["errors"], bounds["bounds"]
    if errors.keys() != limits.keys():
        raise ValueError("tensor inventory of the comparison differs from its bounds")
    ratios = {n: errors[n]["max_abs"] / limits[n]["max_abs"] for n in errors}
    over = sorted(
        (n for n in errors if errors[n]["max_abs"] > limits[n]["max_abs"]), key=lambda n: -ratios[n]
    )
    worst = max(ratios, key=ratios.get)
    explained = comparison.get("explained_updates") or {}
    return dict(
        verdict="PASS" if not over else "FAIL",
        tensors=len(errors),
        over_bound=over,
        worst_tensor=worst,
        worst_ratio=ratios[worst],
        # Extra column: what the proposed explained-update rule says about each over-bound tensor.
        rule_explained=[n for n in over if explained.get(n, {}).get("passed") is True],
        rule_not_explained=[n for n in over if explained.get(n, {}).get("passed") is False],
        rule_not_applicable=[n for n in over if n not in explained],
        pr_head_status=comparison.get("status"),
    )


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def judge(comparison_path: Path, bounds_path: Path) -> dict:
    comparison = read_json(comparison_path)
    if comparison is None:
        return dict(verdict="NO_COMPARISON")
    bounds = read_json(bounds_path)
    result = frozen_verdict(comparison, bounds)
    result["bounds_file"] = bounds_path.name
    result["bounds_sha256_matches"] = comparison.get("thresholds_sha256") == sha256(bounds_path)
    if not result["bounds_sha256_matches"]:
        result["verdict"] = "BOUNDS_MISMATCH"
    return result


def summarize(result_dir: Path, reference_root: Path) -> dict:
    runs, tp_comparisons, tiny = [], [], []
    for engine in ENGINES:
        for precision in PRECISIONS:
            for role in ROLES:
                sizes = tp_sizes(engine, precision, role)
                bounds = reference_root / (
                    f"{role}-fp32-repeat-bounds.json"
                    if precision == "fp32"
                    else f"{role}-cross-precision-bounds.json"
                )
                for tp in sizes:
                    name = f"{engine}-{precision}-{role}-tp{tp}"
                    run = result_dir / name
                    report = read_json(run / "report.json") or {}
                    row = dict(
                        name=name,
                        rc=read_text(result_dir / f"{name}.rc"),
                        seconds=read_text(result_dir / f"{name}.seconds"),
                        status=report.get("status"),
                        commit=report.get("commit"),
                        peak_gib=(
                            report["peak_allocated_bytes"] / 2**30
                            if "peak_allocated_bytes" in report
                            else None
                        ),
                        compare_rc=read_text(result_dir / f"{name}.compare.rc"),
                        compare_seconds=read_text(result_dir / f"{name}.compare.seconds"),
                    )
                    row.update(judge(run / "comparison.json", bounds))
                    if row["rc"] is None:
                        row["verdict"] = "NOT_RUN"
                    elif row["rc"] != "0":
                        row["verdict"] = "RUN_FAILED" if row["rc"] != "124" else "RUN_CAPPED"
                    runs.append(row)
                if sizes == (2, 4):
                    name = f"{engine}-{precision}-{role}-tp-comparison"
                    row = dict(
                        name=name,
                        rc=read_text(result_dir / f"{name}.rc"),
                        seconds=read_text(result_dir / f"{name}.seconds"),
                    )
                    row.update(
                        judge(
                            result_dir / f"{name}.json",
                            reference_root / f"{role}-{precision}-repeat-bounds.json",
                        )
                    )
                    if row["rc"] is None:
                        row["verdict"] = "NOT_RUN"
                    tp_comparisons.append(row)
        name = f"{engine}-tiny"
        rc = read_text(result_dir / f"{name}.rc")
        tiny.append(
            dict(
                name=name,
                rc=rc,
                seconds=read_text(result_dir / f"{name}.seconds"),
                verdict="NOT_RUN" if rc is None else ("PASS" if rc == "0" else "FAIL"),
            )
        )
    rows = runs + tp_comparisons + tiny
    complete = not any(r["verdict"] in ("NOT_RUN", "NO_COMPARISON") for r in rows)
    failed = any(
        r["verdict"] in ("FAIL", "RUN_FAILED", "RUN_CAPPED", "BOUNDS_MISMATCH") for r in rows
    )
    return dict(
        mode=(
            "report-only: verdicts on the frozen bounds; "
            "explained-update rule reported, not applied"
        ),
        commit=read_text(result_dir / "commit.txt"),
        acceptance_sha256=read_text(result_dir / "acceptance-sha256.txt"),
        stopped=read_text(result_dir / "STOPPED"),
        complete=complete,
        # FAIL as soon as any row failed; PASS only if every row passed; INCOMPLETE otherwise.
        frozen_bound_verdict="FAIL" if failed else ("PASS" if complete else "INCOMPLETE"),
        counts={
            v: sum(r["verdict"] == v for r in rows) for v in sorted({r["verdict"] for r in rows})
        },
        runs=runs,
        tp_comparisons=tp_comparisons,
        tiny=tiny,
    )


def fmt(x, spec=""):
    if x is None:
        return "-"
    return format(x, spec) if spec else str(x)


def rule_column(r: dict) -> str:
    if r.get("verdict") not in ("PASS", "FAIL") or "over_bound" not in r:
        return "-"
    if not r["over_bound"]:
        return "no tensor over its bound"
    return (
        f"{len(r['rule_explained'])} explained, {len(r['rule_not_explained'])} not explained, "
        f"{len(r['rule_not_applicable'])} rule n/a"
    )


def write(summary: dict, result_dir: Path) -> None:
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    cols = [
        "name",
        "verdict",
        "rc",
        "seconds",
        "status",
        "peak_gib",
        "compare_seconds",
        "tensors",
        "over_bound",
        "worst_tensor",
        "worst_ratio",
        "pr_head_status",
        "rule",
    ]
    lines = ["\t".join(cols)]
    for r in summary["runs"] + summary["tp_comparisons"] + summary["tiny"]:
        vals = dict(
            r, over_bound=len(r["over_bound"]) if "over_bound" in r else None, rule=rule_column(r)
        )
        lines.append("\t".join(fmt(vals.get(c)) for c in cols))
    (result_dir / "summary.tsv").write_text("\n".join(lines) + "\n")
    stopped = f", stopped: {summary['stopped']}" if summary["stopped"] else ""
    md = [
        "# PR #548 step 6, report-only",
        "",
        "**Mode: report-only.** Every verdict below is judged on the frozen bounds alone "
        "(max_abs per tensor). The explained-update rule proposed in `40221464` is not "
        "accepted by the reviewer; its result is the last column and changes no verdict. "
        "Unlike the PR's `qualify_candidate.sbatch`, this run did not stop at the first "
        "failure.",
        "",
        f"- commit: `{summary['commit']}`",
        f"- acceptance.json sha256: `{summary['acceptance_sha256']}`",
        f"- frozen-bound verdict: **{summary['frozen_bound_verdict']}** "
        f"(complete: {summary['complete']}{stopped}); counts: {summary['counts']}",
        "",
        "| Run | Frozen-bound verdict | Train s | Peak GiB/rank | Compare s "
        "| Tensors over bound | Worst tensor (error / bound) | PR-head compare status "
        "| Explained-update rule (extra column) |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in summary["runs"] + summary["tp_comparisons"]:
        worst = f"`{r['worst_tensor']}` ({r['worst_ratio']:.2f})" if r.get("worst_tensor") else "-"
        md.append(
            f"| {r['name']} | {r['verdict']} | {fmt(r.get('seconds'))} "
            f"| {fmt(r.get('peak_gib'), '.1f')} | "
            f"{fmt(r.get('compare_seconds') if 'compare_seconds' in r else r.get('seconds'))} | "
            f"{fmt(len(r['over_bound']) if 'over_bound' in r else None)} | {worst} | "
            f"{fmt(r.get('pr_head_status'))} | {rule_column(r)} |"
        )
    for r in summary["tiny"]:
        md.append(
            f"| {r['name']} | {r['verdict']} (rc {fmt(r['rc'])}) | {fmt(r['seconds'])} "
            "| - | - | - | - | - | - |"
        )
    over = [r for r in summary["runs"] + summary["tp_comparisons"] if r.get("over_bound")]
    if over:
        md += ["", "## Tensors over their frozen bound", ""]
        for r in over:
            md.append(
                f"- {r['name']}: "
                + ", ".join(
                    f"`{n}`"
                    + (
                        " (rule: explained)"
                        if n in r["rule_explained"]
                        else (
                            " (rule: not explained)"
                            if n in r["rule_not_explained"]
                            else " (rule: n/a)"
                        )
                    )
                    for n in r["over_bound"]
                )
            )
    (result_dir / "summary.md").write_text("\n".join(md) + "\n")


def main(argv: list[str]) -> int:
    if argv[:1] == ["--within-bounds"]:
        comparison, bounds = (read_json(Path(p)) for p in argv[1:3])
        if comparison is None or bounds is None:
            return 1
        return 0 if frozen_verdict(comparison, bounds)["verdict"] == "PASS" else 1
    result_dir, reference_root = Path(argv[0]), Path(argv[1])
    summary = summarize(result_dir, reference_root)
    write(summary, result_dir)
    print(f"frozen-bound verdict: {summary['frozen_bound_verdict']}  counts: {summary['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
