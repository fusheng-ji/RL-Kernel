"""Attribution chart for the task-22 PR body: where the strict arm's time goes on H100.

Style matches make_chart.py (task22-before-after.png): light surface, same categorical slots.

Top: step time per stage, fused native vs strict (round 1), sync, plus async totals (no stage split
was recorded for async). Hatched: the part of the train / recompute gap that is the deterministic
all-reduce's excess over native RS + AG (profiles).
Bottom left: TP communication per 128 MB call. Bottom right: one eager vLLM forward, split into
the strict wrapper layers (host harness) and the rest of the gap.

usage: python make_attribution_chart.py ATTRIBUTION_MD DATA_JSON HOST_DIR OUT_PNG
  ATTRIBUTION_MD  ATTRIBUTION.md; its step table is checked against DATA_JSON
  DATA_JSON       attribution-data.json (values transcribed from ATTRIBUTION.md, with sources)
  HOST_DIR        host-harness JSON results (round1-*.json, round1+task22-*.json)
"""

from __future__ import annotations

import glob
import json
import re
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # categorical slots 1-4 (validated)
S1_LIGHT = "#86b6ef"  # blue ramp step 250 (ordinal companion of slot 1)
NEUTRAL = "#c9c8c2"
NEUTRAL_DARK = "#8a8984"
HATCH_INK = "#0b0b0b"

STAGES = [  # (key in data, legend label, color, label ink)
    ("rollout", "rollout", S1, "white"),
    ("actor train", "actor train", S2, TEXT),
    ("recompute logp", "recompute logp", S3, TEXT),
    ("other", "weight update + other", S4, TEXT),
]


def check_against_attribution(md_path: str, sync: dict, asyn: dict) -> None:
    text = open(md_path).read()
    for stage in ("actor train", "recompute logp", "rollout", "weight update"):
        m = re.search(rf"^\| {stage} \| ([\d.]+) \| ([\d.]+) \|", text, re.M)
        assert m, stage
        assert (float(m.group(1)), float(m.group(2))) == (
            sync["native"][stage],
            sync["strict"][stage],
        ), stage
    m = re.search(r"^\| end-to-end step \(sync\) \| ([\d.]+) \| ([\d.]+) \|", text, re.M)
    assert m and (float(m.group(1)), float(m.group(2))) == (
        sync["native"]["total"],
        sync["strict"]["total"],
    )
    m = re.search(r"^\| end-to-end step \(async[^|]*\| ([\d.]+) \| ([\d.]+) \|", text, re.M)
    assert m and (float(m.group(1)), float(m.group(2))) == (asyn["native"], asyn["strict"])


def ratios_from_attribution(md_path: str) -> dict:
    """Step ratios as ATTRIBUTION.md states them (from unrounded step times)."""
    text = open(md_path).read()
    out = {}
    for mode in ("sync", "async"):
        m = re.search(rf"^\| end-to-end step \({mode}[^\n]*\(([\d.]+)x\)", text, re.M)
        assert m, mode
        out[mode] = float(m.group(1))
    return out


def host_ms_per_forward(host_dir: str, name: str, layers: int) -> float:
    values = [
        json.load(open(p))["per_layer_host_us_median"]
        for p in sorted(glob.glob(f"{host_dir}/{name}-*.json"))
    ]
    assert values, name
    return statistics.median(values) * layers / 1000.0


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def seg(ax, y, left, width, color, h, label=None, ink=TEXT, hatch=None):
    ax.barh(y, width, h, left=left, color=color, edgecolor=SURFACE, lw=1.5)
    if hatch:
        ax.barh(y, width, h, left=left, color="none", edgecolor=HATCH_INK, lw=0, hatch=hatch)
    if label:
        ax.text(left + 0.12 * h, y, label, ha="left", va="center", fontsize=8.5, color=ink)


def main() -> None:
    md_path, data_path, host_dir, out = sys.argv[1:5]
    data = json.load(open(data_path))
    sync, asyn = data["sync_s_per_step"], data["async_s_per_step"]
    comm, eager = data["tp_comm"], data["eager_forward_ms"]
    check_against_attribution(md_path, sync, asyn)
    ratios = ratios_from_attribution(md_path)

    for arm in ("native", "strict"):
        d = sync[arm]
        d["other"] = d["total"] - sum(d[k] for k in ("rollout", "actor train", "recompute logp"))
    ar_excess = {
        "actor train": comm["train_call_s"]["strict"] - comm["train_call_s"]["native"],
        "recompute logp": comm["recompute_call_s"]["strict"] - comm["recompute_call_s"]["native"],
    }

    plt.rcParams.update(
        {"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "hatch.linewidth": 0.7}
    )
    fig = plt.figure(figsize=(11, 7.2), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.45, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    for ax in (ax_a, ax_b, ax_c):
        style(ax)

    # Top: step time per stage.
    h = 0.62
    rows = {"sync_native": 3.45, "sync_strict": 2.6, "async_native": 1.1, "async_strict": 0.3}
    for arm in ("native", "strict"):
        y = rows[f"sync_{arm}"]
        left = 0.0
        for key, _, color, ink in STAGES:
            width = sync[arm][key]
            seg(ax_a, y, left, width, color, h, label=f"{width:.2f}", ink=ink)
            if arm == "strict" and key != "other":
                delta = width - sync["native"][key]
                ax_a.text(left + width / 2, y - h / 2 - 0.08, f"+{delta:.2f} s", ha="center",
                          va="top", fontsize=8.5, color=TEXT2)  # fmt: skip
            if arm == "strict" and key in ar_excess:
                ex = ar_excess[key]
                ax_a.barh(y, ex, h, left=left + width - ex, color="none", edgecolor=HATCH_INK,
                          lw=0, hatch="////")  # fmt: skip
            left += width
        total = sync[arm]["total"]
        tail = f"{total:.2f} s" + (f"   {ratios['sync']:.2f}x" if arm == "strict" else "")
        ax_a.text(total + 0.25, y, tail, va="center", fontsize=9.5, color=TEXT,
                  fontweight="bold" if arm == "strict" else "normal")  # fmt: skip
    for arm in ("native", "strict"):
        y = rows[f"async_{arm}"]
        seg(ax_a, y, 0.0, asyn[arm], NEUTRAL, h,
            label="no per-stage split recorded; rollout-bound" if arm == "strict" else None,
            ink=TEXT)  # fmt: skip
        tail = f"{asyn[arm]:.2f} s" + (f"   {ratios['async']:.2f}x" if arm == "strict" else "")
        ax_a.text(asyn[arm] + 0.25, y, tail, va="center", fontsize=9.5, color=TEXT,
                  fontweight="bold" if arm == "strict" else "normal")  # fmt: skip
    ax_a.set_yticks(
        list(rows.values()),
        ["sync   native fused", "sync   strict (round 1)", "async   native fused",
         "async   strict (round 1)"],
    )  # fmt: skip
    ax_a.set_xlim(0, 30.5)
    ax_a.set_ylim(-0.25, 4.4)
    ax_a.set_xlabel("seconds per training step (10 steps)")
    ax_a.set_title(
        "Where the strict arm's step time goes: 2 x 4 H100, Qwen3-8B, TP4, vs fused native",
        loc="left", fontsize=11, color=TEXT,
    )  # fmt: skip
    handles = [Patch(facecolor=c, edgecolor=SURFACE, label=lab) for _, lab, c, _ in STAGES]
    handles.append(Patch(facecolor="white", edgecolor=HATCH_INK, hatch="////", lw=0.6,
                         label="det. all-reduce over native RS + AG"))  # fmt: skip
    ax_a.legend(handles=handles, frameon=False, fontsize=8.5, ncol=5, loc="upper left",
                bbox_to_anchor=(0.0, 1.0), handlelength=1.6, columnspacing=1.2)  # fmt: skip

    # Bottom left: TP communication per 128 MB call.
    native_ms = (comm["native_rs_us"] + comm["native_ag_us"]) / 1000.0
    strict_ms = comm["det_all_reduce_ms"]
    yb = [1.0, 0.0]
    ax_b.barh(yb[0], native_ms, 0.55, color=NEUTRAL, edgecolor=SURFACE)
    ax_b.barh(yb[1], strict_ms, 0.55, color=NEUTRAL_DARK, edgecolor=SURFACE)
    ax_b.barh(yb[1], strict_ms - native_ms, 0.55, left=native_ms, color="none",
              edgecolor=HATCH_INK, lw=0, hatch="////")  # fmt: skip
    for y, v in zip(yb, (native_ms, strict_ms)):
        ax_b.text(v + 0.03, y, f"{v:.2f} ms", va="center", fontsize=9.5, color=TEXT)
    ax_b.set_yticks(yb, ["native\nNCCL RS + AG", "strict\nfixed-tree AR"])
    ax_b.set_xlim(0, 1.75)
    ax_b.set_ylim(-0.45, 2.05)
    ax_b.set_xlabel("ms per call (profiles)")
    ax_b.set_title("TP communication per 128 MB call", loc="left", fontsize=11, color=TEXT)
    tr, rc = comm["train_call_s"], comm["recompute_call_s"]
    ax_b.text(
        0.0, 0.98,
        f"per train call {tr['native']:.2f} -> {tr['strict']:.2f} s\n"
        f"per recompute call {rc['native']:.2f} -> {rc['strict']:.2f} s",
        transform=ax_b.transAxes, fontsize=8.5, color=TEXT2, va="top",
    )  # fmt: skip

    # Bottom right: one eager vLLM forward.
    layers = eager["layers"]
    wrap_before = host_ms_per_forward(host_dir, "round1", layers)
    wrap_after = host_ms_per_forward(host_dir, "round1+task22", layers)
    cut = wrap_before - wrap_after
    rest = eager["strict"] - eager["native"] - wrap_before
    yc = [1.0, 0.0]
    ax_c.barh(yc[0], eager["native"], 0.55, color=NEUTRAL, edgecolor=SURFACE, lw=1.5)
    ax_c.barh(yc[1], eager["native"], 0.55, color=NEUTRAL, edgecolor=SURFACE, lw=1.5)
    ax_c.barh(yc[1], wrap_before, 0.55, left=eager["native"], color=S1, edgecolor=SURFACE, lw=1.5)
    ax_c.barh(yc[1], cut, 0.55, left=eager["native"], color="none", edgecolor=HATCH_INK, lw=0,
              hatch="////")  # fmt: skip
    ax_c.barh(yc[1], rest, 0.55, left=eager["native"] + wrap_before, color=S1_LIGHT,
              edgecolor=SURFACE, lw=1.5)  # fmt: skip
    ax_c.text(eager["native"] + 0.6, yc[0], f"{eager['native']:.1f} ms", va="center",
              fontsize=9.5, color=TEXT)  # fmt: skip
    ax_c.text(eager["strict"] + 0.6, yc[1], f"{eager['strict']:.1f} ms", va="center",
              fontsize=9.5, color=TEXT, fontweight="bold")  # fmt: skip
    ax_c.text(eager["native"] + wrap_before + 1.0, yc[1], "library host paths", va="center",
              fontsize=8.5, color=TEXT)  # fmt: skip
    ax_c.set_yticks(yc, ["native\nfused", "strict\n(round 1)"])
    ax_c.set_xlim(0, 82)
    ax_c.set_ylim(-0.45, 2.05)
    ax_c.set_xlabel("ms per eager forward (vLLM, TP1, batch 128)")
    ax_c.set_title("One eager vLLM forward", loc="left", fontsize=11, color=TEXT)
    ax_c.text(
        0.0, 0.98,
        f"strict wrappers {wrap_before:.1f} ms, hatched: the {cut:.1f} ms this PR cuts\n"
        f"library host paths {rest:.1f} ms: cuBLASLt / FA4 dispatch (follow-up)",
        transform=ax_c.transAxes, fontsize=8.5, color=TEXT2, va="top",
    )  # fmt: skip

    fig.subplots_adjust(left=0.16, right=0.98, top=0.94, bottom=0.09)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(out, {"wrappers_ms": round(wrap_before, 2), "cut_ms": round(cut, 2),
                "rest_ms": round(rest, 2), "ar_excess_s": ar_excess})  # fmt: skip


if __name__ == "__main__":
    main()
