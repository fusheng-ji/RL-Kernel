# SPDX-License-Identifier: Apache-2.0
"""Charts for the task 17 PR (RFC #872), computed with the PR's own capture / report code.

Run from an RL-Kernel checkout of the PR branch (or with it on ``PYTHONPATH``):

    python make_charts.py --out charts/ [--dapo-parquet dapo-math-17k.parquet --heldout data/heldout]

1. ``t17-round1-step-time.png``: steady-state step time of the round-1 H100 re-run
   (fused native vs strict, sync and async), from the test fixtures through ``capture`` and
   ``report.ratio_with_ci``.
2. ``t17-decontamination.png``: DAPO-Math-17k rows removed by the plain 13-gram rule and by
   the protocol rule (13-grams found in >= 20 training prompts ignored). Needs the raw DAPO
   parquet and the prepared held-out files; recomputed with ``prepare_data``'s own code.
3. ``t17-report-sample.png``: an example of the report's timing and staleness output, from
   the same round-1 fixtures (GSM8K, 10 updates, no held-out evaluations). Not a baseline result.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import rl_engine  # noqa: E402
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (  # noqa: E402
    capture,
    prepare_data,
    report,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (  # noqa: E402
    load_view,
)

REPO = Path(rl_engine.__file__).resolve().parents[1]
ROUND1 = REPO / "tests/integrations/orchestrators/areal/outcome/fixtures/round1"
RUNS = {
    # key: (fixture, label, arm colour, mode line style)
    "S2": ("S2-sync-native-fused", "native, fused kernels", "native", "-"),
    "S3": ("S3-sync-rlk-round1", "strict (RL-Kernel round 1)", "strict", "-"),
    "Y3": ("Y3-async-native-fused", "native, fused kernels", "native", "--"),
    "Y2": ("Y2-async-rlk-round1", "strict (RL-Kernel round 1)", "strict", "--"),
}
SOURCE_NOTE = (
    "Qwen3-8B, GSM8K, batch 32 x 4, Megatron TP4 + vLLM TP4 on 2 x 4 H100, 10 updates; "
    "from the round-1 H100 re-run stats (test fixtures)"
)

# Reference palette (dataviz skill), light mode.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
COLOR = {"native": "#2a78d6", "strict": "#eb6834"}
AQUA = "#1baf7a"
MUTED = "#b9b8b1"
WIDTH_IN, DPI = 12.3, 130  # ~1600 px


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12.5,
            "axes.titlelocation": "left",
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
            "font.size": 10.5,
        }
    )


def _record(key: str) -> dict[str, Any]:
    run = ROUND1 / RUNS[key][0]
    return capture.capture(run, stats_path=run / "stats.jsonl", run_json=run / "run.json")


def _mean_ci(values: Sequence[float], samples: int = report.BOOTSTRAP_SAMPLES) -> tuple[float, float, float]:
    rng = random.Random(0)
    draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(samples))
    return statistics.fmean(values), draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]


def _note(fig: Any, text: str) -> None:
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=9, color=INK_2)


# 1 -------------------------------------------------------------------------------------------


def step_time_chart(out: Path) -> dict[str, Any]:
    durations = {key: report.steady_durations(_record(key)) for key in RUNS}
    summary: dict[str, Any] = {}
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.6))
    width, gap = 0.34, 0.02
    for g, (mode, base, cand) in enumerate((("sync", "S2", "S3"), ("async", "Y3", "Y2"))):
        tops = []
        for i, key in enumerate((base, cand)):
            mean, lo, hi = _mean_ci(durations[key])
            arm = RUNS[key][2]
            x = g + (i - 0.5) * (width + gap)
            ax.bar(x, mean, width, color=COLOR[arm], zorder=2)
            ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt="none", ecolor=INK_2,
                        elinewidth=1.4, capsize=5, zorder=3)  # fmt: skip
            ax.text(x, hi + 0.5, f"{mean:.2f} s", ha="center", va="bottom", fontsize=10.5)
            tops.append(hi)
            summary[key] = {"mean_s": mean, "ci95": [lo, hi], "n_updates": len(durations[key])}
        ratio, rlo, rhi = report.ratio_with_ci(durations[base], durations[cand])
        assert ratio is not None and rlo is not None and rhi is not None
        summary[f"{mode}_ratio"] = [ratio, rlo, rhi]
        y = max(tops) + 3.2
        ax.annotate("", xy=(g + 0.5 * (width + gap), y - 0.6), xytext=(g - 0.5 * (width + gap), y - 0.6),
                    arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 1})  # fmt: skip
        ax.text(g, y, f"strict / native {ratio:.2f}x  [{rlo:.2f}, {rhi:.2f}]", ha="center",
                va="bottom", fontsize=11, fontweight="bold")  # fmt: skip
    ax.set_xticks([0, 1], ["sync (offpolicyness 0)", "async (max offpolicyness 1)"])
    ax.tick_params(axis="x", length=0, labelsize=11)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("steady-state time per update (s)")
    ax.set_ylim(0, 36)
    ax.set_xlim(-0.6, 1.6)
    ax.set_title("Round-1 step time reproduced from run artefacts by the task 17 capture and report code")
    ax.legend(handles=[Patch(color=COLOR["native"], label="native, fused kernels (B0 setting)"),
                       Patch(color=COLOR["strict"], label="strict (RL-Kernel round 1)")],
              loc="upper right")  # fmt: skip
    _note(fig, f"Mean of updates 2-10 (first skipped); bars: 95 % bootstrap CI of the mean, "
               f"ratio: 95 % bootstrap CI over updates.\n{SOURCE_NOTE}.")  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "t17-round1-step-time.png", dpi=DPI)
    plt.close(fig)
    return summary


# 2 -------------------------------------------------------------------------------------------


def decontamination_counts(dapo_parquet: Path, heldout: Path, min_prompts: int) -> dict[str, Any]:
    from rl_engine.integrations.orchestrators.vime.experiments.dense.prepare_dapo_data import (
        convert,
    )

    held = {
        name: [json.loads(line)["problem"] for line in (heldout / f"{name}.jsonl").open()]
        for name in prepare_data.DECONTAMINATE_AGAINST
    }
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "dapo-converted.jsonl"
        converted = convert(dapo_parquet, staging)
        frequent = prepare_data.frequent_grams(staging, min_prompts)
        plain = prepare_data.Decontaminator(held)
        rule = prepare_data.Decontaminator(held, ignored_grams=frequent)
        unique = plain_hits = rule_hits = touched = 0
        for line in staging.open(encoding="utf-8"):
            problem = prepare_data.problem_of(json.loads(line)["prompt"][0]["content"])
            unique += 1
            hit = plain.match(problem) is not None
            plain_hits += hit
            rule_hits += rule.match(problem) is not None
            if hit:
                grams = prepare_data.ngrams(prepare_data.normalize_problem(problem))
                touched += any(g in plain.grams and g in frequent for g in grams)
    return {
        "rows_read": converted["rows_read"],
        "unique": unique,
        "min_prompts": min_prompts,
        "ignored_grams": len(frequent & set(plain.grams)),
        "plain_removed": plain_hits,
        "protocol_removed": rule_hits,
        "plain_removed_touching_stock_grams": touched,
    }


def decontamination_chart(out: Path, c: dict[str, Any]) -> None:
    specific = c["protocol_removed"]
    stock_only = c["plain_removed"] - specific
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.8))
    rows = (
        ("plain 13-gram rule", c["plain_removed"], stock_only),
        ("protocol rule", c["protocol_removed"], 0),
    )  # fmt: skip
    for y, (label, total, stock) in zip((1, 0), rows):
        ax.barh(y, specific, 0.5, color=COLOR["strict"], zorder=2)
        if stock:
            ax.barh(y, stock - 2, 0.5, left=specific + 2, color=MUTED, zorder=2)
            ax.text(specific + stock / 2, y, f"{stock} only via stock phrasing", ha="center",
                    va="center", fontsize=10.5, color=INK)  # fmt: skip
        ax.text(specific / 2, y, f"{specific}", ha="center", va="center", fontsize=10.5,
                color="white", fontweight="bold")  # fmt: skip
        kept = c["unique"] - total
        ax.text(total + 8, y, f"{total} removed  ->  {kept:,} kept", ha="left", va="center",
                fontsize=11, fontweight="bold")  # fmt: skip
    ax.set_yticks([1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, c["plain_removed"] * 1.62)
    ax.set_ylim(-0.6, 2.0)
    ax.set_xlabel(f"training prompts removed (of {c['unique']:,} deduplicated DAPO-Math-17k rows)")
    ax.set_title("Decontamination of DAPO-Math-17k against AIME 2024 and MATH500")
    ax.legend(handles=[Patch(color=COLOR["strict"], label="exact match, or a 13-gram specific to a held-out problem"),
                       Patch(color=MUTED, label="matched only through stock competition phrasing")],
              loc="upper right", ncol=1)  # fmt: skip
    _note(fig, f"Protocol rule: exact normalised match, or a shared 13-gram, ignoring 13-grams found in "
               f">= {c['min_prompts']} training prompts (protocol data.train.decontamination_ignore_grams_in_min_prompts).\n"
               f"{c['rows_read']:,} source rows -> {c['unique']:,} unique (VIME converter). "
               f"{c['plain_removed_touching_stock_grams']} of the plain rule's removals share a stock-phrasing "
               f"13-gram ({c['ignored_grams']} such grams); {c['plain_removed_touching_stock_grams'] - stock_only} "
               "of them also share a specific one and stay removed.")  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "t17-decontamination.png", dpi=DPI)
    plt.close(fig)


# 3 -------------------------------------------------------------------------------------------


def report_sample_chart(out: Path) -> dict[str, Any]:
    records = []
    for key in RUNS:
        record = _record(key)
        record["phase"] = "example"
        records.append(record)
    rep = report.build_report(records, load_view())
    by_id = rep["_records"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for key, (run_id, label, arm, dash) in RUNS.items():
        record = by_id[run_id]
        steps = record["steps"]
        mode = record["mode"]
        style = {"color": COLOR[arm], "linestyle": dash, "linewidth": 2, "marker": "o", "markersize": 4}
        xs = [s["updates"] for s in steps]
        axes[0].plot(xs, [s["duration_s"] - s.get("excluded_s", 0.0) for s in steps], **style)
        gpu_h = [(s["launch_clock_s"]) * record["n_gpus"] / 3600 for s in steps]
        axes[1].plot(gpu_h, [s["cum_generated_tokens"] / 1e6 for s in steps], **style,
                     label=f"{label}, {mode}")  # fmt: skip
    axes[0].set_xlabel("updates")
    axes[0].set_ylabel("time per update (s)")
    axes[0].set_title("Per-update wall time")
    axes[1].set_xlabel("GPU-hours (clock from launch x 8 GPUs)")
    axes[1].set_ylabel("generated tokens (millions)")
    axes[1].set_title("Generated tokens vs GPU-hours")
    ax = axes[2]
    names, lag = [], {"lag 0": [], "lag 1": [], "lag 2+": []}
    for run_id, label, arm, _ in RUNS.values():
        s = by_id[run_id]["realized_staleness"]
        names.append(f"{'native' if arm == 'native' else 'strict'}, {by_id[run_id]['mode']}")
        lag["lag 0"].append(s["lag0_fraction"])
        lag["lag 1"].append(s["lag1_fraction"])
        lag["lag 2+"].append(s["lag2plus_fraction"])
    left = [0.0] * len(names)
    for (name, values), color in zip(lag.items(), (COLOR["native"], AQUA, COLOR["strict"])):
        ax.barh(range(len(names)), values, 0.55, left=left, color=color, label=name, zorder=2,
                edgecolor=SURFACE, linewidth=1.5)  # fmt: skip
        for i, (start, value) in enumerate(zip(left, values)):
            if value >= 0.2:
                ax.text(start + value / 2, i, f"{name}: {value:.2f}", ha="center", va="center",
                        fontsize=9, color="white" if color != AQUA else INK)  # fmt: skip
        left = [a + b for a, b in zip(left, values)]
    for i, run_id in enumerate(r[0] for r in RUNS.values()):
        s = by_id[run_id]["realized_staleness"]
        ax.text(1.02, i, f"mean lag {s['mean_lag']:.2f}\nlag 2+: {s['lag2plus_fraction']:.3f}", va="center", fontsize=9.5, color=INK_2)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.5)
    ax.set_xticks([0, 0.5, 1.0])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("fraction of trained tokens (token-weighted)")
    ax.set_title("Realized staleness")
    handles = [Line2D([], [], color=COLOR["native"], lw=2, label="native, fused kernels"),
               Line2D([], [], color=COLOR["strict"], lw=2, label="strict (RL-Kernel round 1)"),
               Line2D([], [], color=INK_2, lw=2, label="sync"),
               Line2D([], [], color=INK_2, lw=2, ls="--", label="async")]  # fmt: skip
    axes[0].legend(handles=handles, loc="upper right", fontsize=9)
    fig.suptitle("Example of the report output (timing and staleness panels): not a baseline result",
                 x=0.01, ha="left", fontsize=13)  # fmt: skip
    _note(fig, "Held-out curves (score vs updates, generated tokens, wall-clock and GPU-hours) need "
               "evaluations; these 10-update GSM8K runs have none.\n" + SOURCE_NOTE + ".")  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out / "t17-report-sample.png", dpi=DPI)
    plt.close(fig)
    keys = ("arm", "runs", "step_time_s", "step_time_vs_native", "step_time_vs_native_ci95", "staleness")
    return {g["mode"]: [{k: r.get(k) for k in keys} for r in g["rows"]]
            for g in rep["groups"]}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dapo-parquet", type=Path, help="raw data/dapo-math-17k.parquet")
    parser.add_argument("--heldout", type=Path, help="prepare_data output heldout/ directory")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    numbers: dict[str, Any] = {"step_time": step_time_chart(args.out)}
    numbers["report_rows"] = report_sample_chart(args.out)
    if args.dapo_parquet and args.heldout:
        view = load_view()
        counts = decontamination_counts(args.dapo_parquet, args.heldout,
                                        view.decontamination_min_prompts)  # fmt: skip
        decontamination_chart(args.out, counts)
        numbers["decontamination"] = counts
    (args.out / "chart_numbers.json").write_text(json.dumps(numbers, indent=1, default=str) + "\n")
    print(json.dumps(numbers, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
