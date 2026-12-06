"""Accuracy chart for the INK-56 ops PR body: mean |error| against an FP64 golden (accuracy.py output).

    python make_accuracy_chart.py <accuracy.json> <out.png>
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = (("strict", "strict (this PR)", "#2a78d6"), ("miles", "Miles / TorchTitan trainer", "#eda100"),
          ("torchtitan", None, "#eda100"), ("sglang", "SGLang serving kernel", "#1baf7a"))
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
data = json.load(open(sys.argv[1]))
ops = [k for k, v in data.items() if isinstance(v, dict)][::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
h = 0.26
seen = set()
for i, op in enumerate(ops):
    present = [(k, lab, c) for k, lab, c in SERIES if k in data[op]]
    for j, (k, lab, c) in enumerate(present):
        y = i + ((len(present) - 1) / 2 - j) * h
        v = data[op][k]["mean_abs"]
        label = (lab or "Miles / TorchTitan trainer")
        ax.barh(y, v, height=h * 0.86, color=c, label=None if label in seen else label)
        seen.add(label)
        ax.text(v * 1.1, y, f"{v:.1e}", va="center", fontsize=7, color=INK2)
ax.set_xscale("log")
ax.set_yticks(range(len(ops)), ops)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel(f"mean |output - FP64 golden| at {data['tokens']} tokens, {data['device']} (log scale, lower is better)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=160)
print("ok")
