"""Render the WS1 performance charts from the committed W3 bench JSONs (B200 280f087f9, H100 26bbaf213)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
B200 = json.load(open(D / "b200-bench-280f087f9.json"))["rows"]
H100 = json.load(open(D / "h100-bench-26bbaf213.json"))["rows"]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# 1. LM head: ours tc vs cuBLAS + eager vs FFMA (v1)
series = [("Ours: fused tensor-core LM head (v3)", "tc", BLUE),
          ("cuBLAS BF16 GEMM + eager softcap/log_softmax", "cublas", ORANGE),
          ("Ours: FP32 FFMA det_gemm path (v1)", "ffma", AQUA)]
groups = [("T=1024\nfwd", "ink32_lm_head/T1024", "fwd"), ("T=1024\nfwd+bwd", "ink32_lm_head/T1024", "fwd_bwd"),
          ("T=4096\nfwd", "ink32_lm_head/T4096", "fwd"), ("T=4096\nfwd+bwd", "ink32_lm_head/T4096", "fwd_bwd")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, facecolor=SURF)
w = 0.26
for ax, (title, rows) in zip(axes, (("B200 (SM100)", B200), ("H100 (SM90)", H100))):
    style(ax)
    for i, (label, key, color) in enumerate(series):
        xs = [g + (i - 1) * (w + 0.02) for g in range(len(groups))]
        vals = [rows[r][f"{key}_{m}"] for _, r, m in groups]
        ax.bar(xs, vals, width=w, color=color, label=label, edgecolor=SURF, linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v * 1.08, f"{v:.3g}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_title(title, color=INK, loc="left", fontsize=11)
axes[0].set_ylabel("median ms (log scale), lower is better")
axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
fig.suptitle("INK-32 LM head + softcap + selected logprob, hidden 2304, vocab 201024, Miles image "
             "(torch 2.14.1, Triton 3.8.0)", x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout()
fig.savefig(OUT / "ws1-lm-head-perf.png", dpi=150, facecolor=SURF)

# 2. Other WS1 rows at the largest size: ours vs the eager reference, fwd+bwd
rows_spec = [
    ("INK-06 embedding T=16384", "ink06_embedding/T16384", "torch_fwd_bwd", "triton_fwd_bwd", "torch F.embedding"),
    ("INK-10 short conv C=2304 T=16384", "ink10_short_conv_c2304/T16384", "miles_fwd_bwd", "triton_fwd_bwd",
     "Miles ShortConv expression (eager torch)"),
    ("INK-16 dynamic KV conv T=16384", "ink16_dynamic_kv_conv/T16384", "miles_fwd_bwd", "triton_fwd_bwd",
     "Miles ShortConv expression (eager torch)"),
    ("INK-17 O-proj + residual T=16384", "ink17_o_residual/T16384", "cublas_fwd_bwd", "triton_fwd_bwd",
     "cuBLAS BF16 + add"),
    ("INK-32 softcap logprob T=4096", "ink32_40_logprob/T4096", "ink32_unfused_fwd_bwd", "ink32_fused_fwd_bwd",
     "unfused (ours, v1)"),
    ("INK-40 vocab logprob T=4096", "ink32_40_logprob/T4096", "ink40_unfused_fwd_bwd", "ink40_fused_fwd_bwd",
     "unfused (ours, v1)"),
]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, facecolor=SURF)
h = 0.36
for ax, (title, rows) in zip(axes, (("B200 (SM100)", B200), ("H100 (SM90)", H100))):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ys = list(range(len(rows_spec)))[::-1]
    ours = [rows[r][o] for _, r, _, o, _ in rows_spec]
    ref = [rows[r][b] for _, r, b, _, _ in rows_spec]
    ax.barh([y + h / 2 + 0.01 for y in ys], ours, height=h, color=BLUE, label="Ours (Triton, batch-invariant)",
            edgecolor=SURF, linewidth=2)
    ax.barh([y - h / 2 - 0.01 for y in ys], ref, height=h, color=ORANGE, label="Reference (see label)",
            edgecolor=SURF, linewidth=2)
    for y, v in zip(ys, ours):
        ax.text(v * 1.06, y + h / 2, f"{v:.3g}", va="center", fontsize=8, color=INK2)
    for y, v in zip(ys, ref):
        ax.text(v * 1.06, y - h / 2, f"{v:.3g}", va="center", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yticks(ys, [f"{n}\nvs {lbl}" for n, _, _, _, lbl in rows_spec], fontsize=8.5)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel("fwd+bwd median ms (log scale), lower is better")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=8.5)
fig.suptitle("Other WS1 rows, forward + backward, Miles image (torch 2.14.1, Triton 3.8.0)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "ws1-rows-perf.png", dpi=150, facecolor=SURF)
print("ok")
