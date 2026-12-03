"""Per-step async chart for the task-22 H100 A/B (style of task22-before-after.png).

Top: step time per training step (steps 2-10; step 1 is warm-up) for fused native, strict before and
strict after. Bottom: update_weights per step, split by phase: a step whose rollout wait is short
used a prefetched batch, so its weight update pauses in-flight generation; a step that waited for a
full rollout updates an idle engine.

usage: python make_h100_async_chart.py RESULTS_DIR OUT_PNG
  RESULTS_DIR  h100-handoff/rfc872-t22-strict-perf-20261201-results on the results branch
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"
NEUTRAL = "#8a8984"

RUNS = [  # (label, run, color, marker)
    ("fused native", "YN-async-native-fused", NEUTRAL, "s"),
    ("strict before", "YB-async-strict-before", S1, "o"),
    ("strict after (this PR)", "YA-async-strict-after", S2, "o"),
]
PREFETCHED_MAX_ROLLOUT_S = 1.0  # rollout wait below this: the batch was already there


def per_step(results: str, run: str) -> list[dict]:
    perf = json.load(open(f"{results}/runs/{run}/run/perf.json"))
    (arm,) = perf.values()
    return arm["per_step"][arm["skip"]:]


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    results, out = sys.argv[1:3]
    data = {label: per_step(results, run) for label, run, _, _ in RUNS}

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.4), facecolor=SURFACE,
                                   gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.45})  # fmt: skip
    for ax in (ax1, ax2):
        style(ax)

    for label, _, color, marker in RUNS:
        rows = data[label]
        x = [r["global_step"] + 1 for r in rows]
        ax1.plot(x, [r["step_seconds"] for r in rows], color=color, lw=2, marker=marker, ms=6,
                 label=label)  # fmt: skip
    after = data["strict after (this PR)"]
    stall = max(after, key=lambda r: r["timeperf/update_weights"])
    sx = stall["global_step"] + 1
    ax1.annotate(
        f"step {sx}: {stall['step_seconds']:.0f} s, of which {stall['timeperf/update_weights']:.0f} s\n"
        "update_weights (30 s HTTP callback timeout\nin AReaL's controller, GPUs idle)",
        xy=(sx, stall["step_seconds"]), xytext=(sx + 0.6, stall["step_seconds"] - 9),
        fontsize=8.5, color=TEXT, arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8},
    )  # fmt: skip
    ax1.set_xticks(range(2, 11))
    ax1.set_xlim(1.6, 10.4)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("step time (s)")
    ax1.set_title("Async (--max-offpolicyness 1), 2 x 4 H100, Qwen3-8B TP4: step time per step",
                  loc="left", fontsize=11, color=TEXT)  # fmt: skip
    ax1.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)

    w = 0.26
    for j, (label, _, color, _) in enumerate(RUNS):
        rows = data[label]
        for r in rows:
            x = r["global_step"] + 1 + (j - 1) * (w + 0.02)
            prefetched = r["timeperf/rollout"] < PREFETCHED_MAX_ROLLOUT_S
            v = r["timeperf/update_weights"]
            shown = min(v, 9.5)
            ax2.bar(x, shown, w, color=color if prefetched else "none", edgecolor=color, lw=1.4)
            if v > shown:
                ax2.text(x, shown + 0.15, f"{v:.0f} s", ha="center", va="bottom", fontsize=8.5,
                         color=TEXT)  # fmt: skip
    ax2.set_xticks(range(2, 11))
    ax2.set_xlim(1.6, 10.4)
    ax2.set_ylim(0, 10.5)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("update_weights (s)")
    ax2.set_title("update_weights per step: filled = prefetched batch (pauses in-flight generation), "
                  "outline = waited for rollout", loc="left", fontsize=10, color=TEXT)  # fmt: skip

    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.08)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
