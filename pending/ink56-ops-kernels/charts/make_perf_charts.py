"""Latency charts for the INK-56 ops PR body from the committed bench JSONs.

    python make_perf_charts.py <data dir> <out dir>
data: b200-bench.json / b200-o3.json (handoff 8b540eaa3 reference/), h100-bench.json / h100-o3.json
(results 61f17c2eb ink56-ops-K4 / K5).
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D, O = sys.argv[1], sys.argv[2]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
REF, NATIVE, STRICT = "#eb6834", "#eda100", "#2a78d6"  # categorical slots 2, 4, 1
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
TOKENS = 16384
SHORT = {
    "INK-08 attn_res_mix (5 src + addend)": "INK-08 AttnRes (5 src + addend)",
    "INK-20 message_gate": "INK-20 message gate",
    "INK-13 sink_gate": "INK-13 sink gate",
    "INK-11 relative_projection": "INK-11 rel. projection (exact)",
    "INK-11 relative_projection exact=False": "INK-11 rel. projection (MMA)",
    "INK-07/12 q_l2_clip + tau": "INK-07/12 Q L2 clip + tau",
    "INK-07/12 rel_l2_clip + tau": "INK-07/12 rel L2 clip + tau",
    "INK-28 merge_expert_rows (weighted)": "INK-28 expert merge",
    "INK-28 update_block_residual": "INK-28 residual update",
}


def rows(path):
    data = json.load(open(path))
    return [r for r in data["results"] if r["tokens"] == TOKENS]


def style(ax):
    ax.set_xscale("log")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
for gi, (gpu, path) in enumerate((("B200", f"{D}/b200-bench.json"), ("H100", f"{D}/h100-bench.json"))):
    rs = rows(path)
    names = [SHORT[r["op"]] for r in rs][::-1]
    rs = rs[::-1]
    y = range(len(rs))
    for ci, (title, series) in enumerate((
        ("forward", (("PyTorch reference", "ref_fwd_ms", REF), ("Miles native", "native_fwd_ms", NATIVE),
                     ("strict (this PR)", "strict_fwd_ms", STRICT))),
        ("forward + backward", (("PyTorch reference", "ref_fwd_bwd_ms", REF),
                                ("strict (this PR)", "strict_fwd_bwd_ms", STRICT))),
    )):
        ax = axes[gi][ci]
        h = 0.8 / len(series)
        for si, (label, key, color) in enumerate(series):
            ys = [i + (len(series) - 1 - si - (len(series) - 1) / 2) * h for i in y]
            vals = [r.get(key) for r in rs]
            ax.barh([yy for yy, v in zip(ys, vals) if v], [v for v in vals if v], height=h * 0.86,
                    color=color, label=label)
            if key.startswith("strict"):
                for yy, v in zip(ys, vals):
                    ax.text(v * 1.08, yy, f"{v:.2f}", va="center", fontsize=7, color=INK2)
        style(ax)
        ax.set_yticks(list(y), names)
        ax.set_title(f"{gpu}, {title}", loc="left", fontsize=10, color=INK)
        if gi == 1:
            ax.set_xlabel(f"median ms at {TOKENS} tokens (log scale, lower is better)")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{O}/ink56-ops-latency-16384.png", dpi=160)

# O3 before/after speedups
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ci, (title, key) in enumerate((("forward", "fwd"), ("forward + backward", "fwd_bwd"))):
    ax = axes[ci]
    ops = None
    for gi, (gpu, path, color) in enumerate((("B200", f"{D}/b200-o3.json", STRICT),
                                            ("H100", f"{D}/h100-o3.json", "#1baf7a"))):
        rs = [r for r in json.load(open(path))["rows"] if r["tokens"] == TOKENS][::-1]
        ops = [r["op"] for r in rs]
        vals = [r[f"before_{key}_ms"] / r[f"after_{key}_ms"] for r in rs]
        ys = [i + (0.2 if gi == 0 else -0.2) for i in range(len(rs))]
        ax.barh(ys, vals, height=0.36, color=color, label=gpu)
        for yy, v in zip(ys, vals):
            ax.text(v * 1.03, yy, f"{v:.2f}x", va="center", fontsize=7, color=INK2)
    if key == "fwd_bwd":
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, 3.0)
    ax.axvline(1.0, color=INK2, linewidth=0.8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(range(len(ops)), ops)
    ax.set_title(f"O3 speedup over v1 kernels, {title}", loc="left", fontsize=10)
    ax.set_xlabel(f"before / after at {TOKENS} tokens" + (" (log scale, higher is better)" if key == "fwd_bwd" else " (higher is better)"))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{O}/ink56-ops-o3-16384.png", dpi=160)
print("ok")
