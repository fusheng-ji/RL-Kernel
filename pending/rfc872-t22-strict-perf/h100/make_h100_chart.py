"""H100 A/B chart for the task-22 PR body (same style as task22-before-after.png).

Top: sync step time per stage on 2 x 4 H100 (Qwen3-8B, TP4): fused native, strict before, strict
after (strict = mean of the two runs per arm). Bottom left: the deterministic all-reduce in the
rank-0 profile, per call, before vs after. Bottom right: H100 TP4 all-reduce microbenchmark.

usage: python make_h100_chart.py RESULTS_DIR OUT_PNG
  RESULTS_DIR  h100-handoff/rfc872-t22-strict-perf-20261201-results on the results branch
"""

from __future__ import annotations

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3 (validated)
NEUTRAL = "#c9c8c2"

ARMS = [  # (label, runs, color); colors follow task22-before-after.png: before blue, after orange
    ("fused native", ["SN-sync-native-fused"], NEUTRAL),
    ("strict before", ["SB-sync-strict-before", "SB2-sync-strict-before-repeat"], S1),
    ("strict after (this PR)", ["SA-sync-strict-after", "SA2-sync-strict-after-repeat"], S2),
]
METRICS = [  # (key in perf.json means, label)
    ("train_step", "actor train"),
    ("recompute_logp", "recompute logp"),
    ("rollout", "rollout"),
    ("step_seconds", "step"),
]


def means(results: str, run: str) -> dict:
    perf = json.load(open(f"{results}/runs/{run}/run/perf.json"))
    (arm,) = perf.values()
    return arm["means"]


def profile_rows(results: str) -> dict:
    """det all_reduce seconds per call from SUMMARY.md's profile table (rr_table.py output)."""
    out = {}
    pat = re.compile(r"^\| (P[AB])-profile-strict-\w+ \| (\w+)-v3-1 \|(?: [\d.]+ \|){5} ([\d.]+) \|$")
    for line in open(f"{results}/SUMMARY.md"):
        m = pat.match(line.strip())
        if m:
            out[(m.group(1), m.group(2))] = float(m.group(3))
    assert len(out) == 4, out
    return out


def style(ax, axis="x") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(True, axis=axis, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    results, out = sys.argv[1:3]
    arm_means = {}
    for label, runs, _ in ARMS:
        rows = [means(results, r) for r in runs]
        arm_means[label] = {k: sum(r[k] for r in rows) / len(rows) for k, _ in METRICS}
    prof = profile_rows(results)
    bench = json.load(open(f"{results}/gpu-checks/bench-tp4.json"))
    assert all(r["bitwise_two_shot_equals_one_shot"] for r in bench["rows"])

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(11, 7.6), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], hspace=0.42, wspace=0.3)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    for ax in (ax_a, ax_b):
        style(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    style(ax_c, "both")

    # Top: sync stage times, three arms per stage.
    h = 0.26
    before, after = arm_means["strict before"], arm_means["strict after (this PR)"]
    yticks = []
    for i, (key, label) in enumerate(METRICS):
        base = (len(METRICS) - 1 - i) * 1.15
        yticks.append(base)
        for j, (arm, _, color) in enumerate(ARMS):
            y = base + (1 - j) * (h + 0.03)
            v = arm_means[arm][key]
            ax_a.barh(y, v, h, color=color, edgecolor=SURFACE)
            txt = f"{v:.2f} s"
            if arm.startswith("strict after"):
                txt += f"   {v / before[key]:.2f}x of before"
            ax_a.text(v + 0.2, y, txt, va="center", fontsize=8.5, color=TEXT,
                      fontweight="bold" if arm.startswith("strict after") else "normal")  # fmt: skip
    ax_a.set_yticks(yticks, [lab for _, lab in METRICS])
    ax_a.set_xlim(0, 33)
    ax_a.set_xlabel("seconds per training step (sync, 10 steps, first skipped)")
    ax_a.set_title("H100 A/B: 2 x 4 H100, Qwen3-8B, Megatron TP4 + vLLM TP4, sync",
                   loc="left", fontsize=11, color=TEXT)  # fmt: skip
    ax_a.legend(
        handles=[Patch(facecolor=c, label=lab) for lab, _, c in ARMS],
        frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.97), ncol=1,
    )  # fmt: skip
    ax_a.text(
        0.99, 1.0, "strict arms: mean of 2 runs each; all strict runs 0 mismatching tokens",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT2,
    )  # fmt: skip

    # Bottom left: det all-reduce in the profile.
    calls = [("train_batch", "train call"), ("forward_batch", "recompute call")]
    yb = []
    for i, (call, label) in enumerate(calls):
        base = (len(calls) - 1 - i) * 1.0
        yb.append(base)
        for j, (tag, color) in enumerate((("PB", S1), ("PA", S2))):
            y = base + (0.5 - j) * 0.36
            v = prof[(tag, call)]
            ax_b.barh(y, v, 0.32, color=color, edgecolor=SURFACE)
            txt = f"{v:.2f} s"
            if tag == "PA":
                txt += f"  (-{prof[('PB', call)] - v:.2f} s)"
            ax_b.text(v + 0.03, y, txt, va="center", fontsize=8.5, color=TEXT)
    ax_b.set_yticks(yb, [lab for _, lab in calls])
    ax_b.set_xlim(0, 2.9)
    ax_b.set_xlabel("det. all-reduce GPU time per call (s, rank-0 profile)")
    ax_b.set_title("Deterministic all-reduce in training", loc="left", fontsize=11, color=TEXT)

    # Bottom right: microbenchmark.
    rows = bench["rows"]
    mib = [r["size_bytes"] / 2**20 for r in rows]
    ax_c.plot(mib, [r["us"]["one_shot"] for r in rows], color=S1, lw=2, marker="o", ms=5,
              label="one-shot (before)")  # fmt: skip
    ax_c.plot(mib, [r["us"]["two_shot"] for r in rows], color=S2, lw=2, marker="o", ms=5,
              label="two-shot (after)")  # fmt: skip
    ax_c.plot(mib, [r["us"]["nccl_rs_ag"] for r in rows], color=S3, lw=2, marker="o", ms=5,
              ls="--", label="NCCL RS + AG (native, ref.)")  # fmt: skip
    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log")
    ticks = [m for m in (0.5, 2, 8, 32, 128) if min(mib) <= m <= max(mib)]
    ax_c.set_xticks(ticks, [f"{m:g}" for m in ticks])
    yt = [30, 100, 300, 1000]
    ax_c.set_yticks(yt, [str(v) for v in yt])
    ax_c.minorticks_off()
    ax_c.axvline(bench["default_two_shot_min_bytes"] / 2**20, color=TEXT2, lw=1, ls=":")
    last = rows[-1]
    ax_c.text(
        0.98, 0.04,
        f"128 MiB: {last['us']['one_shot']:.0f} -> {last['us']['two_shot']:.0f} us, "
        f"{last['two_shot_speedup']:.2f}x\nbitwise equal at every size",
        transform=ax_c.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT,
    )  # fmt: skip
    ax_c.set_xlabel("message size (MiB, BF16); dotted: default threshold")
    ax_c.set_ylabel("us per all-reduce")
    ax_c.set_title(f"All-reduce microbenchmark, TP{bench['world_size']}, H100",
                   loc="left", fontsize=11, color=TEXT)  # fmt: skip
    ax_c.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.subplots_adjust(left=0.13, right=0.98, top=0.94, bottom=0.08)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(out, json.dumps({k: {m: round(v, 3) for m, v in d.items()} for k, d in arm_means.items()}))
    print({f"{k[0]}/{k[1]}": v for k, v in prof.items()})


if __name__ == "__main__":
    main()
