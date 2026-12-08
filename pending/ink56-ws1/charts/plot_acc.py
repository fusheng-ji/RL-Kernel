"""Render the WS1 LM head accuracy / batch-invariance chart from acc_probe.py output."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

d = json.load(open(sys.argv[1]))
OUT = Path(sys.argv[2])
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.labelcolor": INK2})
names = [("ours_tc (v3)", "Ours: fused tensor-core LM head (v3)"),
         ("ours_ffma_fused (v2)", "Ours: fused FFMA logprob (v2)"),
         ("ours_ffma (v1)", "Ours: FFMA det_gemm + logprob (v1)"),
         ("cublas_fp32_eager", "cuBLAS FP32 GEMM + eager"),
         ("cublas_bf16_eager", "cuBLAS BF16 GEMM + eager")]
panels = [("logp_max_abs_err_vs_fp64", "logprob: max |error| vs FP64 golden"),
          ("logp_batch_variance_max_abs", "logprob: batch variance (max |diff|)"),
          ("dh_batch_variance_max_abs", "dHidden: batch variance (max |diff|)")]
lm = d["lm_head"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True, facecolor=SURF)
ys = list(range(len(names)))[::-1]
for ax, (key, title) in zip(axes, panels):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    vals = [lm[k][key] for k, _ in names]
    pos = [v for v in vals if v > 0]
    lo = min(pos) / 10 if pos else 1e-7
    ax.set_xscale("log")
    ax.set_xlim(lo, max(pos) * 20 if pos else 1)
    for y, (k, _), v in zip(ys, names, vals):
        color = BLUE if k.startswith("ours") else ORANGE
        if v == 0:
            ax.text(lo * 1.3, y, "0  (bit-identical)", va="center", fontsize=9, color=BLUE, fontweight="bold")
        else:
            ax.barh(y, v, height=0.55, left=lo, color=color, edgecolor=SURF, linewidth=2)
            ax.text(v * 1.15, y, f"{v:.2g}", va="center", fontsize=8.5, color=INK2)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
axes[0].set_yticks(ys, [n for _, n in names], fontsize=9)
s = d["shapes"]
fig.suptitle(f"INK-32 LM head logprob, {s['tokens']} tokens x hidden {s['hidden']} x vocab {s['vocab_rows']} "
             f"(B200, torch {d["torch"].split("+")[0]} / Triton {d['triton']}). Batch variance: rows computed in "
             f"batches of 1, 64, 1024 and alone at 3 positions vs the same rows in the 4096 batch.",
             x=0.01, ha="left", fontsize=9.5, color=INK, wrap=True)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "ws1-lm-head-accuracy-bi.png", dpi=150, facecolor=SURF)
print("ok")
