#!/usr/bin/env python
"""Charts (PNG) and their tables for the cuda_perf_closeout FA4 PR.

    python -I plot.py --dir <this folder>

1. g6-step.png: G6 seconds per step by phase (steps 2-8, median), #553 ring vs FA4 Ulysses vs stock.
2. attention-candidates.png: forward + backward of 7 heads x 4,296 rows, B200 and H100, per candidate,
   marked by whether it passes every invariance check (repeat, head shards, batch).
Palette: the validated categorical order (blue, orange, teal) on the light surface, a muted gray for the
small sync segment; bars are direct-labelled and every chart has a table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, MUTED = "#2a78d6", "#eb6834", "#1f9e89", "#a8a7a2"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)

# G6, 8 x B200, steps 2-8 medians (s): gen, old_log_prob, update_actor, update_weights; step median
G6 = [
    ("R/R, #553 (ring CP)", (138.7, 45.4, 251.2, 7.2), 444.3),
    ("R/R, FA4 deterministic (Ulysses CP)", (47.3, 18.0, 73.7, 7.4), 147.1),
    ("P/P, stock verl-omni", (22.5, 4.5, 14.0, 6.0), 48.7),
]
PHASES = ("rollout (gen)", "old_log_prob", "update_actor", "weight sync")
COLORS = (S1, S2, S3, MUTED)

NAMES = {
    "h3_full_553": "#553 h3_full (today)",
    "h3_flash_576": "#576 h3_flash",
    "fa4_deterministic": "FA4, deterministic",
    "flex": "FlexAttention",
    "fa4": "FA4, default backward",
    "sdpa_flash": "SDPA flash",
    "sdpa_cudnn": "SDPA cuDNN",
    "sdpa_efficient": "SDPA mem-efficient",
}


def g6(out: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for row, (label, parts, step) in enumerate(G6):
        left = 0.0
        for value, color in zip(parts, COLORS):
            ax.barh(row, value, left=left, color=color, height=0.55, edgecolor=SURFACE, linewidth=2)
            if value > 25:
                ax.text(left + value / 2, row, f"{value:.0f}", ha="center", va="center", color="white", fontsize=9)
            left += value
        ax.text(left + 6, row, f"{step:.1f} s / step", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(G6)), [g[0] for g in G6])
    ax.invert_yaxis()
    ax.set_xlim(0, 520)
    ax.set_xlabel("seconds per training step (steps 2-8, median)")
    ax.set_title("G6 on 8 x B200: R/R step 444 s -> 147 s with FA4, still bitwise")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    ax.legend(handles, PHASES, ncol=4, loc="lower right", bbox_to_anchor=(1.0, -0.42))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "g6-step.png", dpi=120)
    lines = ["| Arm | step | gen | old_log_prob | update_actor | update_weights |", "|---|---:|---:|---:|---:|---:|"]
    for label, parts, step in G6:
        lines.append(f"| {label} | {step:.1f} | " + " | ".join(f"{p:.1f}" for p in parts) + " |")
    return "\n".join(lines)


def _rows(report):
    rows = []
    for r in report["candidates"]:
        name = r["candidate"]
        if name not in NAMES or not r.get("ok") or name.endswith("_detalg"):
            continue
        ok = r["repeat_bitwise"] and all(r["head_shard_bitwise"].values()) and r["batch_bitwise"]
        rows.append((NAMES[name], r["ms"]["7"]["forward_backward"], r["ms"]["14"]["forward"], ok, r["rel_l2_vs_fp64"]["out"]))
    return rows


def attention(d: Path, out: Path) -> str:
    data = {"B200": _rows(json.loads((d / "attn-b200.json").read_text())), "H100": _rows(json.loads((d / "attn-h100.json").read_text()))}
    order = [n for n, *_ in sorted(data["B200"], key=lambda r: r[1])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (gpu, rows) in zip(axes, data.items()):
        by = {r[0]: r for r in rows}
        for i, name in enumerate(order):
            if name not in by:
                ax.text(0.33, i, "not run", va="center", fontsize=9, color=INK2)
                continue
            _, fb, _, ok, _ = by[name]
            ax.barh(i, fb, color=S1 if ok else S2, height=0.6)
            ax.text(fb * 1.12, i, f"{fb:.2f} ms" + ("" if ok else "  (not invariant)"), va="center", fontsize=9, color=INK if ok else INK2)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 400)
        ax.set_title(f"{gpu}")
        ax.set_xlabel("forward + backward, 7 heads x 4,296 rows, BF16 (ms, log scale)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (S1, S2)]
    fig.legend(handles, ["bitwise repeat, head-shard (56 -> 14 / 7) and batch invariant", "fails at least one of them"], ncol=2, loc="lower center")
    fig.suptitle("Attention candidates for the H3 grid", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out / "attention-candidates.png", dpi=120)
    lines = ["| Candidate | invariant | B200 fwd 14 h | B200 fwd+bwd 7 h | H100 fwd 14 h | H100 fwd+bwd 7 h | rel. L2 vs FP64 (B200) |", "|---|---|---:|---:|---:|---:|---:|"]
    h100 = {r[0]: r for r in data["H100"]}
    for name, fb, f14, ok, err in sorted(data["B200"], key=lambda r: r[1]):
        h = h100.get(name)
        lines.append(f"| {name} | {'yes' if ok else 'no'} | {f14:.2f} | {fb:.2f} | {h[2]:.2f} | {h[1]:.2f} | {err:.2e} |" if h else f"| {name} | {'yes' if ok else 'no'} | {f14:.2f} | {fb:.2f} | - | - | {err:.2e} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    out = args.dir
    tables = "## G6\n\n" + g6(out) + "\n\n## Attention candidates\n\n" + attention(args.dir, out) + "\n"
    (out / "tables.md").write_text(tables)
    print(tables)


if __name__ == "__main__":
    main()
