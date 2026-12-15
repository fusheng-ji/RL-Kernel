"""LT_CACHE chart for the task-22 PR body (static PNG, light surface).

Per workload (sync, async): wall time of native (N), strict (S) and strict + RL_KERNEL_DET_GEMM_LT_CACHE=1 (L),
split into eager mixed prefill/decode steps and CUDA-graph decode steps (median over each arm group's repeats).

usage: python make_lt_chart.py ARMS_DIR OUT_PNG HANDOFF_DIR (holds rr_ep_table.py)
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else ".")
from rr_ep_table import load_steps, phase_stats  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
MIXED, DECODE = "#eb6834", "#2a78d6"

GROUPS = {"N": ["N1", "N2"], "S": ["S1", "S2"], "L": ["L1"]}
LABELS = {"N": "native", "S": "strict", "L": "strict + LT_CACHE"}


def phase_sums(arms: Path, arm: str, phase: str) -> tuple[float, float, float]:
    """Wall s, eager mixed-step period sum s and decode-step period sum s of one phase (rank 0, as table.md)."""
    meta = json.loads((arms / arm / "arm.json").read_text())
    wall = next(p["wall_s"] for p in meta["phases"] if p["label"] == phase)
    stats = phase_stats(load_steps(arms / arm, phase))
    return wall, stats["mixed"]["period_sum_s"], stats["decode"]["period_sum_s"]


def main() -> None:
    arms, out = Path(sys.argv[1]), sys.argv[2]
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), facecolor=SURFACE)
    for ax, mode in zip(axes, ["sync", "async"]):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        rows = []
        for key in ["N", "S", "L"]:
            vals = [phase_sums(arms, a, f"{mode}-{r}") for a in GROUPS[key] for r in (0, 1)]
            rows.append((key, *(statistics.median(v[i] for v in vals) for i in range(3))))
        ys = list(range(len(rows)))[::-1]
        for y, (key, wall, mixed, decode) in zip(ys, rows):
            ax.barh(y, mixed, color=MIXED, height=0.6, label="eager mixed steps" if y == ys[0] else None)
            ax.barh(y, decode, left=mixed, color=DECODE, height=0.6, label="graph decode steps" if y == ys[0] else None)
            ratio = "" if key == "N" else f"  ({wall / rows[0][1]:.2f}× native)"
            ax.text(mixed + decode + 0.3, y, f"{wall:.1f} s{ratio}", va="center", fontsize=9, color=TEXT)
        ax.set_yticks(ys, [LABELS[r[0]] for r in rows])
        ax.set_xlim(0, max(r[2] + r[3] for r in rows) * 1.35)
        ax.set_xlabel("seconds (median over repeats)")
        ax.set_title(f"{mode}: rollout wall time by step kind", loc="left", fontsize=11, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main()
