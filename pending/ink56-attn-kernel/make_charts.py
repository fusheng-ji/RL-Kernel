"""Charts for the INK-56 attention PR body (static PNG, light surface).

Inputs: data/b200-AK2-bench.json, data/h100-r2-AK2-bench.json (runbook stage AK2) and,
when present, data/prior_art.json (benchmarks/operators/attention/prior_art_inkling2_attention.py).
Usage: python make_charts.py <pr-body dir>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6b68", "#e4e4e1", "#fcfcfb"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


def bars(ax, labels, series, ylabel, fmt="{:.2f}", log=False, fs=7.5):
    n = len(series)
    width = 0.8 / n
    for i, (name, color, values) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(labels))]
        vals = [v if v is not None else 0.0 for v in values]
        ax.bar(xs, vals, width * 0.92, color=color, label=name, edgecolor=SURFACE, linewidth=1)
        for x, v in zip(xs, values):
            if v is not None:
                ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=fs, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")


def rows(path):
    return {r["case"]: r for r in json.load(open(path)) if "case" in r}


TRAIN = [
    ("local 6144", "local\n6144"),
    ("full 6144", "full\n6144"),
    ("local 6144+4096+2048+1024", "local\n13k (4 docs)"),
    ("full 6144+4096+2048+1024", "full\n13k (4 docs)"),
]
DECODE = [("decode local B32x6144", "decode local\nB32 x 6144"), ("decode full B32x6144", "decode full\nB32 x 6144")]


def training(d, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, gpu in zip(axes, ("B200", "H100")):
        r = rows(d / "data" / f"{gpu.lower()}{'-r2' if gpu == 'H100' else ''}-AK2-bench.json")
        bars(
            ax,
            [lab for _, lab in TRAIN],
            [
                ("INK-56 strict (Triton)", BLUE, [r[c]["ours_fwd_bwd_ms"] for c, _ in TRAIN]),
                ("Miles flex_attention (trainer)", ORANGE, [r[c]["flex_fwd_bwd_ms"] for c, _ in TRAIN]),
            ],
            "forward + backward, ms (lower is better)",
            fmt="{:.1f}",
        )
        ax.set_title(gpu, loc="left", color=INK, fontsize=11)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(
        "Training layer forward + backward (Hq 24 / Hkv 8 / D 128, relative bias extent 1024)",
        x=0.01,
        ha="left",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "ink56-attn-train-fwd-bwd.png", dpi=150)


def forward(d, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cases = TRAIN + DECODE
    for ax, gpu in zip(axes, ("B200", "H100")):
        r = rows(d / "data" / f"{gpu.lower()}{'-r2' if gpu == 'H100' else ''}-AK2-bench.json")
        bars(
            ax,
            [lab for _, lab in cases],
            [
                ("INK-56 strict (Triton)", BLUE, [r[c]["ours_fwd_ms"] for c, _ in cases]),
                ("Miles flex_attention", ORANGE, [r[c].get("flex_fwd_ms") for c, _ in cases]),
                ("SGLang FA4 rel_bias (serving)", AQUA, [r[c].get("fa4_fwd_ms") for c, _ in cases]),
            ],
            "forward, ms (lower is better)",
            fmt="{:.2f}",
        )
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(gpu, loc="left", color=INK, fontsize=11)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle(
        "Forward: packed prefill / training layouts and paged decode (flex: training layouts only)",
        x=0.01,
        ha="left",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "ink56-attn-forward.png", dpi=150)


def accuracy(d, out):
    p = d / "data" / "prior_art.json"
    if not p.exists():
        return
    acc = [r for r in json.load(open(p)) if r.get("check") == "accuracy_vs_fp64"]
    impls = [("ours", "INK-56 strict", BLUE), ("flex", "Miles flex_attention", ORANGE),
             ("fa4", "SGLang FA4 rel_bias", AQUA)]
    metrics = [("out", "context"), ("lse", "LSE"), ("dq", "d q"), ("dk", "d k"), ("dv", "d v"),
               ("drel", "d rel")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, layer in zip(axes, ("local", "full")):
        series = []
        for key, name, color in impls:
            row = next((r for r in acc if r["impl"] == key and r["layer"] == layer), None)
            if row is None:
                continue
            series.append((name, color, [row.get(m) for m, _ in metrics]))
        bars(ax, [lab for _, lab in metrics], series, "relative L2 error vs float64 (log)",
             fmt="{:.1g}", log=True, fs=6.5)
        ax.set_title(f"{layer} layer, one 2500-token document", loc="left", color=INK, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=3, fontsize=9)
    fig.suptitle("Accuracy against a float64 dense reference\n(flex returns a BF16 context; FA4 has no backward)",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "ink56-attn-accuracy.png", dpi=150)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    out = d / "charts"
    out.mkdir(exist_ok=True)
    training(d, out)
    forward(d, out)
    accuracy(d, out)
