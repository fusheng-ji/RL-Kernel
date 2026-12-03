# SPDX-License-Identifier: Apache-2.0
"""Charts for the #872 task-16 training-quality protocol (PR #906).

Reads the protocol YAML through the protocol module, so every number comes from
the shipped protocol and its rules:

    PYTHONPATH=<RL-Kernel checkout> python make_charts.py [--protocol P] [--out-dir D]

1. protocol-break-even.png: fewer steps an RL-Kernel arm needs, by step-time ratio.
2. protocol-scoring-rule.png: target, margin and sustained rule on an
   illustrative curve, plus the margins against eval sampling noise.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl_engine.integrations.orchestrators.areal.experiments.protocol import (  # noqa: E402
    DEFAULT_PROTOCOL_PATH,
    EvalPoint,
    break_even_step_fraction,
    final_window_score,
    load_protocol,
    sustained_time_to_target,
    target_from_b0,
)

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DPI = 200


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def break_even_chart(protocol: dict, out: Path) -> None:
    ratios = protocol["prototype_cost"]["strict_vs_fused_native"]
    faster = protocol["pilot_decision"]["faster_time_ratio"]
    r = np.linspace(1.0, 1.5, 201)
    even = np.array([break_even_step_fraction(x) for x in r]) * 100
    threshold = (1 - faster / r) * 100  # steps ratio s with s * r <= faster

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)

    # Illustrative #872 example: target at step 40 instead of 60-70.
    low, high = (1 - 40 / 60) * 100, (1 - 40 / 70) * 100
    ax.axhspan(low, high, color=AQUA, alpha=0.12, linewidth=0)
    ax.text(
        1.005,
        (low + high) / 2,
        "#872 example: target at step 40 instead of 60-70 (33-43% fewer steps)",
        va="center",
        fontsize=9,
        color=TEXT_2,
    )
    ax.plot(r, even, color=BLUE, linewidth=2, label="break-even: same wall-clock as native")
    ax.plot(
        r,
        threshold,
        color=ORANGE,
        linewidth=2,
        linestyle="--",
        label=f"pilot 'faster in time': time ratio <= {faster:.2f}",
    )
    ax.text(1.47, 46, "arm faster than native", ha="right", fontsize=10, color=TEXT_2)
    ax.text(1.47, 3, "native faster", ha="right", fontsize=10, color=TEXT_2)

    labels = {"sync_step_time": "sync", "async_step_time": "async"}
    for key, ratio in ratios.items():
        if key not in labels:
            continue
        need = break_even_step_fraction(ratio) * 100
        ax.plot([ratio], [need], "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, mew=2)
        ax.annotate(
            f"round 1 {labels[key]}: {ratio:.2f}x -> {need:.1f}%",
            (ratio, need),
            xytext=(12, -16),
            textcoords="offset points",
            fontsize=10,
            color=TEXT,
        )

    ax.set_xlim(1.0, 1.5)
    ax.set_ylim(0, 50)
    ax.set_xlabel("strict / fused-native step time (x)", color=TEXT_2, fontsize=10)
    ax.set_ylabel("fewer steps to target needed (%)", color=TEXT_2, fontsize=10)
    ax.set_title(
        "Steps an RL-Kernel arm must save to beat native wall-clock",
        loc="left",
        fontsize=12,
        color=TEXT,
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(
        0.01,
        0.01,
        "Fewer steps needed = 1 - 1/r. Round-1 ratios: H100 2x4, Qwen3-8B TP4, 10-step GSM8K, "
        "CUDA graphs and fused RoPE on both arms.",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def _curve(steps: np.ndarray, start: float, gain: float, tau: float, wiggle) -> list[float]:
    base = start + gain * (1 - np.exp(-steps / tau))
    return [float(v) for v in base + np.asarray(wiggle)]


def scoring_rule_chart(protocol: dict, out: Path) -> None:
    targets = protocol["targets"]
    primary = targets["primary_benchmark"]
    fraction = targets["fraction_of_b0_gain"]
    window = targets["final_window_evals"]
    min_gain = targets["min_b0_gain"][primary]
    margin = protocol["score_margin"][primary]
    consecutive = protocol["time_to_target"]["consecutive_evals"]
    cadence = protocol["evaluation"]["cadence_steps"]
    steps_total = protocol["phases"]["pilot_a"]["steps"]
    steps = np.arange(0, steps_total + cadence, cadence)
    n = len(steps)

    # Illustrative curves only (fixed wiggle, no data).
    wiggle = 0.006 * np.sin(np.arange(n) * 1.7)
    start = 0.55
    b0 = _curve(steps, start, 0.20, 90, wiggle)
    fast = _curve(steps, start, 0.20, 55, -wiggle)
    fast[5] += 0.06  # one lucky evaluation that is not sustained
    slow = _curve(steps, start, 0.20, 230, wiggle * 0.5)
    slow[-2:] = [v + 0.02 for v in slow[-2:]]

    b0_final = final_window_score(b0, window)
    target = target_from_b0(b0[0], b0_final, fraction, min_gain)

    def points(scores):
        return [EvalPoint(int(s), float(s), v) for s, v in zip(steps, scores)]

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11, 5), dpi=1600 / 11, gridspec_kw={"width_ratios": [3.2, 1]}
    )
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    _style(ax2)

    ax.axhspan(b0_final - margin, b0_final, color=BLUE, alpha=0.10, linewidth=0)
    ax.axhline(b0_final, color=BLUE, linewidth=1, linestyle=":")
    ax.axhline(target, color=TEXT, linewidth=1, linestyle="--")
    ax.axhline(b0[0], color=TEXT_2, linewidth=1, linestyle=":")
    left = 3
    backing = {"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.9, "pad": 1.5}
    ax.text(
        left,
        b0[0] - 0.012,
        "step-0 score s0 (same checkpoint for every arm)",
        fontsize=9,
        color=TEXT_2,
    )
    ax.text(
        left + 8,
        b0_final + 0.004,
        f"B0 final (last {window} evals)",
        fontsize=9,
        color=TEXT_2,
        bbox=backing,
    )
    ax.text(
        left + 8,
        b0_final - margin / 2,
        f"margin {margin * 100:.1f} pts",
        va="center",
        fontsize=9,
        color=TEXT_2,
        bbox=backing,
    )
    ax.text(
        steps_total * 0.92,
        target + 0.005,
        f"target = s0 + {fraction:.0%} of B0 gain",
        ha="right",
        fontsize=9,
        color=TEXT,
        bbox=backing,
    )
    ax.annotate(
        "",
        xy=(left + 2, b0_final),
        xytext=(left + 2, b0[0]),
        arrowprops={"arrowstyle": "<->", "color": TEXT_2, "lw": 1},
    )
    ax.text(
        left + 4,
        (b0[0] + target) / 2 + 0.02,
        "B0 gain",
        rotation=90,
        va="center",
        fontsize=9,
        color=TEXT_2,
    )

    series = [
        ("B0 (native)", b0, BLUE),
        ("arm A", fast, ORANGE),
        ("arm B", slow, AQUA),
    ]
    for label, scores, color in series:
        hit = sustained_time_to_target(points(scores), target, consecutive)
        if hit is None:
            label += ": censored (crossing not confirmed by run end)"
        else:
            label += f": time-to-target at step {hit.step}"
        ax.plot(steps, scores, color=color, linewidth=2, marker="o", markersize=4, label=label)
        if hit is not None:
            ax.plot(
                [hit.step],
                [hit.score],
                "o",
                color=color,
                markersize=11,
                markeredgecolor=TEXT,
                mew=1.5,
            )

    ax.annotate(
        "single eval above target: not sustained",
        (steps[5], fast[5]),
        xytext=(steps[5] + 50, b0_final + 0.035),
        fontsize=9,
        color=TEXT,
        arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 1},
    )
    ax.set_xlim(0, steps_total + 5)
    ax.set_ylim(start - 0.04, b0_final + 0.055)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}"))
    ax.set_xlabel(f"training step (eval every {cadence})", color=TEXT_2, fontsize=10)
    ax.set_ylabel(f"held-out score, {primary} (%)", color=TEXT_2, fontsize=10)
    ax.set_title(
        "Protocol scoring rule on an ILLUSTRATIVE curve (not measured)",
        loc="left",
        fontsize=12,
        color=TEXT,
    )
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor=SURFACE,
        edgecolor=SURFACE,
        framealpha=1.0,
        fontsize=9,
        title=f"ringed = first of {consecutive} consecutive evals >= target",
        title_fontsize=9,
    )

    # Right panel: margins against worst-case eval sampling noise of a difference.
    names, noise, margins = [], [], []
    for item in protocol["evaluation"]["benchmarks"]:
        if item["id"] not in protocol["score_margin"]:
            continue
        se = math.sqrt(0.25 / item["samples_per_problem"] / item["problems"])
        names.append(f"{item['id']}\navg@{item['samples_per_problem']}")
        noise.append(math.sqrt(2) * se * 100)
        margins.append(protocol["score_margin"][item["id"]] * 100)
    x = np.arange(len(names))
    width = 0.36
    bars = [
        (x - width / 2 - 0.01, noise, BLUE, "eval noise of a\ntwo-arm difference (SE)"),
        (x + width / 2 + 0.01, margins, ORANGE, "score margin"),
    ]
    for pos, values, color, label in bars:
        ax2.bar(pos, values, width, color=color, label=label)
        for p, v in zip(pos, values):
            ax2.text(p, v + 0.06, f"{v:.1f}", ha="center", fontsize=9, color=TEXT)
    ax2.set_xticks(x, names)
    ax2.set_ylim(0, max(margins + noise) * 1.35)
    ax2.set_ylabel("points", color=TEXT_2, fontsize=10)
    ax2.set_title("Margin vs eval noise", loc="left", fontsize=12, color=TEXT)
    ax2.legend(loc="upper left", frameon=False, fontsize=8)

    fig.text(
        0.01,
        0.01,
        "Rules from protocol_v0.yaml: target fraction, final window, sustained evals, margin. "
        "Noise = worst case (p = 0.5 on every problem), sqrt(2) x SE of one eval.",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    break_even_chart(protocol, args.out_dir / "protocol-break-even.png")
    scoring_rule_chart(protocol, args.out_dir / "protocol-scoring-rule.png")
    print("wrote protocol-break-even.png, protocol-scoring-rule.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
