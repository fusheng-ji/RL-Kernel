"""Async repeat (round 2) chart for the task-22 H100 A/B (style of task22-h100-async.png).

Top: step time per step (steps 2-10) of the round-2 pair, YB2 (strict before) and YA2 (strict after),
with round 1's fused-native run for reference. Bottom left: update_weights in prefetched steps, all
four strict runs (the steps whose weight update first pauses in-flight generation). Bottom right:
after / before per round for the training-side times and the step.

Also prints every number ASYNC-R2-ANALYSIS.md quotes.

usage: python make_h100_async_r2_chart.py DATA_DIR OUT_PNG
  DATA_DIR  this folder's data/: r1/runs/<run>/run/perf.json, r2/runs/<run>/run/perf.json and
            recompute-split.json (from recompute_split.py)
"""

from __future__ import annotations

import json
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"  # before blue, after orange (as the other task-22 charts)
NEUTRAL = "#8a8984"

RUNS = {  # key: (round, run)
    "YN": ("r1", "YN-async-native-fused"),
    "YB": ("r1", "YB-async-strict-before"),
    "YA": ("r1", "YA-async-strict-after"),
    "YB2": ("r2", "YB2-async-strict-before-repeat"),
    "YA2": ("r2", "YA2-async-strict-after-repeat"),
}
PREFETCHED_MAX_ROLLOUT_S = 1.0  # rollout wait below this: the batch was already there


def load(data: str) -> tuple[dict, dict]:
    steps = {}
    for key, (rnd, run) in RUNS.items():
        (arm,) = json.load(open(f"{data}/{rnd}/runs/{run}/run/perf.json")).values()
        steps[key] = arm["per_step"][arm["skip"]:]  # steps 2-10
    split = json.load(open(f"{data}/recompute-split.json"))
    fwd = {key: split[run]["forward_s"][1:] for key, (_, run) in RUNS.items()}
    return steps, fwd


def mean(xs) -> float:
    return sum(xs) / len(xs)


def col(rows, key):
    return [r[key] if key == "step_seconds" else r[f"timeperf/{key}"] for r in rows]


def by_step(rows, first: int, last: int) -> list[dict]:
    return [r for r in rows if first <= r["global_step"] + 1 <= last]


def numbers(steps: dict, fwd: dict) -> dict:
    n = {}
    for k, rows in steps.items():
        pre = [r for r in rows if r["timeperf/rollout"] < PREFETCHED_MAX_ROLLOUT_S]
        waited = [r for r in rows if r["timeperf/rollout"] >= PREFETCHED_MAX_ROLLOUT_S]
        n[k] = {
            "train": mean(col(rows, "train_step")),
            "recompute": mean(col(rows, "recompute_logp")),
            "recompute_forward": mean(fwd[k]),
            "rollout_wait": mean(col(rows, "rollout")),
            "update_weights": mean(col(rows, "update_weights")),
            "step": mean(col(rows, "step_seconds")),
            "step_3_10": mean(col(by_step(rows, 3, 10), "step_seconds")),
            "step_7_10": mean(col(by_step(rows, 7, 10), "step_seconds")),
            "uw_prefetched": col(pre, "update_weights"),
            "uw_waited": col(waited, "update_weights"),
            "rollout_wait_waited": mean(col(waited, "rollout")) if waited else None,
            "step_waited": mean(col(waited, "step_seconds")) if waited else None,
            "step_prefetched": mean(col(pre, "step_seconds")),
        }
    return n


def style(ax, axis="y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    data, out = sys.argv[1:3]
    steps, fwd = load(data)
    n = numbers(steps, fwd)

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(11, 7.8), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.5, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    style(ax1)
    style(ax2)
    style(ax3, "x")

    # Top: round-2 step time per step.
    for key, label, color, ls, marker in (
        ("YN", "fused native (round 1, reference)", NEUTRAL, "--", "s"),
        ("YB2", "strict before (YB2)", S1, "-", "o"),
        ("YA2", "strict after, this PR (YA2)", S2, "-", "o"),
    ):
        rows = steps[key]
        ax1.plot([r["global_step"] + 1 for r in rows], col(rows, "step_seconds"), color=color, ls=ls,
                 lw=2, marker=marker, ms=6, label=f"{label}: mean {n[key]['step']:.2f} s")  # fmt: skip
    s8 = by_step(steps["YA2"], 8, 8)[0]
    ax1.annotate(
        f"step 8: recompute {s8['timeperf/recompute_logp']:.1f} s, "
        f"{s8['timeperf/recompute_logp'] - fwd['YA2'][6]:.1f} s of it\nbefore the forward started "
        f"(forward {fwd['YA2'][6]:.2f} s)",
        xy=(8, s8["step_seconds"]), xytext=(8.25, 4.5), fontsize=8.5, color=TEXT,
        arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8},
    )  # fmt: skip
    ax1.set_xticks(range(2, 11))
    ax1.set_xlim(1.6, 10.4)
    ax1.set_ylim(0, 36)
    ax1.set_xlabel("training step (odd steps waited for a full rollout, even steps used a prefetched batch)")
    ax1.set_ylabel("step time (s)")
    ax1.set_title("Async repeat (round 2), --max-offpolicyness 1, 2 x 4 H100, Qwen3-8B TP4: step time per step",
                  loc="left", fontsize=11, color=TEXT)  # fmt: skip
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.02))

    # Bottom left: update_weights in prefetched steps, per run.
    groups = [("YB", "before\nround 1", S1, False), ("YB2", "before\nround 2", S1, True),
              ("YA", "after\nround 1", S2, False), ("YA2", "after\nround 2", S2, True),
              ("YN", "native\nround 1", NEUTRAL, True)]  # fmt: skip
    for i, (key, _, color, filled) in enumerate(groups):
        vals = n[key]["uw_prefetched"]
        xs = [i + (j - (len(vals) - 1) / 2) * 0.09 for j in range(len(vals))]
        ax2.scatter(xs, vals, s=34, color=color if filled else SURFACE, edgecolor=color, lw=1.4, zorder=3)
        m = mean(vals)
        ax2.plot([i - 0.3, i + 0.3], [m, m], color=TEXT, lw=1.6, zorder=4)
        ax2.text(i, 7.75, f"{m:.2f}", ha="center", fontsize=8.5, color=TEXT)
    ax2.set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=8.5)
    ax2.set_ylim(0, 8.2)
    ax2.set_ylabel("update_weights (s)")
    ax2.set_title("update_weights, prefetched steps (bar = mean)", loc="left", fontsize=10.5, color=TEXT)

    # Bottom right: after / before per round.
    rows = [
        ("actor train", "train"),
        ("recompute forward", "recompute_forward"),
        ("recompute (timer)", "recompute"),
        ("update_weights", "update_weights"),
        ("step, as recorded", "step"),
        ("step, steps 7-10", "step_7_10"),
    ]
    h = 0.36
    for i, (label, key) in enumerate(rows):
        base = len(rows) - 1 - i
        for j, (a, b, color) in enumerate((("YA", "YB", NEUTRAL), ("YA2", "YB2", S2))):
            r = n[a][key] / n[b][key]
            y = base + (0.5 - j) * (h + 0.04)
            ax3.barh(y, min(r, 1.3) - 1, h, left=1, color=color, edgecolor=SURFACE)
            txt = f"{r:.3f}x" + ("  (clipped)" if r > 1.3 else "")
            x = max(r, 1) + 0.01 if r < 1.3 else 1.31
            ax3.text(min(x, 1.31), y, txt, va="center", fontsize=8, color=TEXT)
    ax3.axvline(1.0, color=TEXT2, lw=1)
    ax3.set_yticks(range(len(rows) - 1, -1, -1), [r[0] for r in rows], fontsize=9)
    ax3.tick_params(axis="y", length=0)
    ax3.spines["left"].set_visible(False)
    ax3.set_xlim(0.8, 1.45)
    ax3.set_xlabel("strict after / strict before (< 1 = faster)")
    ax3.set_title("After / before per round", loc="left", fontsize=10.5, color=TEXT)
    ax3.legend(
        handles=[Line2D([], [], color=NEUTRAL, lw=6, label="round 1 (YA / YB)"),
                 Line2D([], [], color=S2, lw=6, label="round 2 (YA2 / YB2)")],
        frameon=False, fontsize=8.5, loc="lower right",
    )  # fmt: skip

    fig.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.08)
    fig.savefig(out, dpi=160, facecolor=SURFACE)

    report = {k: {m: ([round(x, 2) for x in v] if isinstance(v, list) else (round(v, 3) if v is not None else None))
                  for m, v in d.items()} for k, d in n.items()}  # fmt: skip
    pooled = {
        arm: [x for k in keys for x in n[k]["uw_prefetched"]]
        for arm, keys in (("before", ("YB", "YB2")), ("after", ("YA", "YA2")))
    }
    report["pooled_uw_prefetched"] = {
        arm: {"n": len(v), "mean": round(mean(v), 3), "sd": round(st.stdev(v), 3), "min": min(v), "max": max(v)}
        for arm, v in pooled.items()
    }  # fmt: skip
    for key in ("step", "step_3_10", "step_7_10", "train", "recompute", "recompute_forward", "update_weights"):
        b = mean([n["YB"][key], n["YB2"][key]])
        a = mean([n["YA"][key], n["YA2"][key]])
        report.setdefault("pooled_two_runs", {})[key] = {"before": round(b, 3), "after": round(a, 3),
                                                          "ratio": round(a / b, 3)}  # fmt: skip
    print(out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
