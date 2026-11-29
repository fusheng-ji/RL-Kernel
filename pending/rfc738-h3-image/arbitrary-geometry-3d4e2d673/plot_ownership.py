"""Row ownership of the three-reference edit (21,653 packed rows) on CP 3 / 5 / 7 (B200 plan artifacts)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # text, ref 0-2, target (validated)
root = Path(sys.argv[2])
grids = [("tp1-cp3-ring", "CP3 ring (also TP2 x CP3: same rows per CP rank)"),
         ("tp1-cp5-ring", "CP5 ring"), ("tp1-cp7-ring", "CP7 ring")]
fx = sys.argv[3] if len(sys.argv) > 3 else "edit_three_refs"

def name(p):
    return "text" if p["kind"] == "text" else ("target" if p["kind"] == "target" else f"reference {p['index']}")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
fig, axes = plt.subplots(len(grids), 1, figsize=(12, 1.55 * len(grids) + 1.3), facecolor=SURFACE)
for ax, (g, title) in zip(axes, grids):
    plan = json.loads((root / g / "summary.json").read_text())["fixtures"][fx]["geometry"]
    n = plan["sequence_length"]
    ax.set_facecolor(SURFACE)
    sources = []
    for r in plan["ranks"]:
        for p in r["pieces"]:
            if sources and sources[-1][0] == name(p):
                sources[-1][2] = p["hi"]
            else:
                sources.append([name(p), p["lo"], p["hi"]])
    order = ["text", "reference 0", "reference 1", "reference 2", "target"]
    gap = n * 0.0012
    for s, lo, hi in sources:
        ax.barh(0, hi - lo - gap, left=lo + gap / 2, height=0.5, color=COLORS[order.index(s)], linewidth=0)
    for r in plan["ranks"]:
        if r["lo"] > 0:
            ax.plot([r["lo"]] * 2, [-0.42, 0.42], color=INK, linewidth=1.6)
        mid = (r["lo"] + r["hi"]) / 2
        inside = [p for p in r["pieces"] if p["kind"] != "text" and (p["first"] > 0)]
        ax.text(mid, 0.5, f"rank {r['rank']}: rows {r['lo']:,}-{r['hi'] - 1:,}", ha="center", va="bottom",
                color=INK, fontsize=8.3)
        cut = [p for p in r["pieces"] if p["kind"] != "text" and p["first"] > 0 and p["lo"] == r["lo"]]
        if cut:
            p = cut[0]
            ax.text(r["lo"] + n * 0.004, -0.5, f"{name(p)} from patch {p['first']:,}", ha="left", va="top",
                    color=INK2, fontsize=7.8)
    ax.set_xlim(0, n); ax.set_ylim(-0.95, 0.95)
    ax.set_yticks([]); ax.set_title(title, loc="left", color=INK, fontsize=10)
    for s in ("top", "right", "left", "bottom"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, length=0); ax.set_xticks([])
grid_plan = json.loads((root / grids[0][0] / "summary.json").read_text())["fixtures"][fx]["geometry"]
handles = [Patch(color=c, label=l) for c, l in zip(COLORS, ["text condition (prompt + Qwen3-VL reference tokens)", "reference 0 (1024 x 1024)", "reference 1 (3000 x 557)", "reference 2 (1200 x 557 crop)", "target (1000 x 1528)"])]
fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.01, 0.035))
fig.suptitle(f"Three-reference edit, {grid_plan['sequence_length']:,} packed rows: which rank holds which rows (shard cuts fall inside references and the target)",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.text(0.01, 0.005, "B200, released weights, plan artifacts of the runner (h3-image-geometry-v1); every grid bitwise equal to Grid(1, 1) on one GPU. Black ticks: CP shard boundaries.",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(sys.argv[1], dpi=150, facecolor=SURFACE)
print("wrote", sys.argv[1])
