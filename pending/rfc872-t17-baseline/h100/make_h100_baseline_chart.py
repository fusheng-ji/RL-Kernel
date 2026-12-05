# SPDX-License-Identifier: Apache-2.0
"""B0 baseline chart for the task 17 PR (RFC #872) from the H100 T17 report.

    python make_h100_baseline_chart.py data t17-h100-baseline.png

``data`` is this folder's ``data/`` or the results directory on the fork's
``handoff/h100-rfc872-t17-baseline-results-20261201`` branch
(``h100-handoff/rfc872-t17-baseline-20261201-results``). Only files that the task 17
``report.py`` wrote are read: ``reports/baseline/{report.json,per_eval.csv,per_step.csv}`` and
``reports/pilot_a-B0-s1-cancelled112/per_step.csv``. Needs matplotlib only.

Panels: held-out MATH500 and AIME 2024 against updates for pilot_a (async, 300 updates) and
full_sync_control (sync, 150 updates), each with its phase's target (dashed); wall time per
update (10-update rolling mean), with the cancelled first pilot_a attempt for reference.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill), light mode; the same as the PR's other charts.
SURFACE, INK, INK_2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b1"
BLUE, AQUA = "#2a78d6", "#1baf7a"
WIDTH_IN, DPI = 12.3, 130  # ~1600 px

RUNS = {
    # run id: (phase, legend label, short name, colour)
    "pilot_a-B0-s1": ("pilot_a", "pilot_a, async (max offpolicyness 1), 300 updates", "pilot_a", BLUE),
    "full_sync_control-B0-s1": (
        "full_sync_control", "full_sync_control, sync, 150 updates", "full_sync_control", AQUA),
}  # fmt: skip
BENCH = (("math500", "MATH500 (primary)"), ("aime2024", "AIME 2024"))
LABEL_BOX = {"boxstyle": "square,pad=0.15", "facecolor": SURFACE, "edgecolor": "none"}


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


def _rolling(values: Sequence[float], window: int) -> list[float]:
    return [statistics.fmean(values[max(0, i - window + 1) : i + 1]) for i in range(len(values))]


def _step_times(path: Path, run_id: str) -> tuple[list[int], list[float]]:
    rows = sorted(
        (int(r["updates"]), float(r["step_time"]))
        for r in csv.DictReader(path.open(encoding="utf-8"))
        if r["run_id"] == run_id
    )
    xs, ys = zip(*rows[1:])  # first update skipped, as in the report's steady-state mean
    return list(xs), _rolling(ys, 10)


def main(argv: list[str]) -> int:
    data, out = Path(argv[0]), Path(argv[1])
    base = data / "reports" / "baseline"
    rep = json.loads((base / "report.json").read_text(encoding="utf-8"))
    groups = {g["phase"]: g for g in rep["groups"]}
    evals = list(csv.DictReader((base / "per_eval.csv").open(encoding="utf-8")))
    _style()

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 4.9))
    for ax, (bench, title) in zip(axes[:2], BENCH):
        finals = []
        for run_id, (phase, label, short, color) in RUNS.items():
            group = groups[phase]
            pts = sorted((int(e["updates"]), float(e["score"])) for e in evals
                         if e["run_id"] == run_id and e["benchmark"] == bench)  # fmt: skip
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=3.2, label=label)
            ax.axhline(group["targets"][bench], color=color, lw=1.1, ls=(0, (4, 3)))
            finals.append((short, group["rows"][0]["quality"][bench]["final"], color))
        ax.text(0.97, 0.04 + 0.075 * len(finals), "final (mean of last 3)", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.5, color=INK_2)  # fmt: skip
        for i, (short, final, color) in enumerate(finals):
            ax.text(0.97, 0.04 + 0.075 * (len(finals) - 1 - i), f"{short} {final:.3f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color=color,
                    fontweight="bold")  # fmt: skip
        ax.set_title(title)
        ax.set_xlabel("updates")
        ax.set_ylabel("held-out score (avg@4)" if bench == "math500" else "held-out score")
        ax.set_xlim(-5, 310)
    axes[0].text(150, groups["pilot_a"]["targets"]["math500"] - 0.012, "dashed: each phase's target",
                 color=INK_2, fontsize=9, va="top", ha="center")  # fmt: skip

    ax = axes[2]
    cancelled = data / "reports" / "pilot_a-B0-s1-cancelled112" / "per_step.csv"
    if cancelled.is_file():
        xs, ys = _step_times(cancelled, "pilot_a-B0-s1")
        ax.plot(xs, ys, color=MUTED, lw=1.6, ls=(0, (3, 2)))
        ax.text(0.97, 0.05, "grey dashed: cancelled pilot_a\nattempt (112 updates)", color=INK_2,
                fontsize=9, ha="right", va="bottom", transform=ax.transAxes)  # fmt: skip
    for run_id, (phase, _label, _short, color) in RUNS.items():
        xs, ys = _step_times(base / "per_step.csv", run_id)
        ax.plot(xs, ys, color=color, lw=2)
        mean = groups[phase]["rows"][0]["step_time_s"]
        ax.text(xs[-1] + 8, ys[-1], f"mean {mean:.1f} s", color=color, fontsize=9.5, va="center",
                ha="left", fontweight="bold", bbox=LABEL_BOX)  # fmt: skip
    ax.set_title("Time per update")
    ax.set_xlabel("updates")
    ax.set_ylabel("seconds per update (10-update mean)")
    ax.set_xlim(-5, 385)
    ax.set_ylim(0, None)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.995))  # fmt: skip
    fig.text(0.01, 0.01,
             "B0 (native, fused kernels), Qwen3-8B-Base, DAPO-Math-17k, seed 1, 2 x 4 H100; held-out "
             "every 10 updates; final = mean of the last 3 evaluations.\nMean time per update: steady "
             "state, first update skipped, checkpoint and eval time removed. From the T17 report "
             "(report.json, per_eval.csv, per_step.csv).",
             ha="left", va="bottom", fontsize=9, color=INK_2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
