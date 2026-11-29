"""Six-step loop time per grid (B200, ed68357e9) from the runner summaries; PNG for the PR body."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES, NEUTRAL = "#2a78d6", "#9a9994"
ORDER = ["tp2-cp1-ring", "tp4-cp1-ulysses", "tp8-cp1-ulysses", "tp1-cp2-ulysses", "tp1-cp2-ring",
         "tp1-cp4-ring", "tp1-cp8-ring", "tp2-cp2-ring", "tp2-cp2-ulysses", "tp2-cp4-ring",
         "tp4-cp2-ring", "tp4-cp2-ulysses"]

def label(g):
    tp, cp, mode = g["tp"], g["cp"], g["cp_mode"]
    if cp == 1: return f"TP{tp}"
    if tp == 1: return f"CP{cp} {mode}"
    return f"TP{tp} x CP{cp} {mode}"

summaries = {p.parent.name: json.loads(p.read_text()) for d in sys.argv[2:] for p in Path(d).glob("*/summary.json")}
rows = [("one GPU (canonical)", None, summaries[ORDER[0]]["fixtures"])] + [(f"{label(summaries[n]['grid'])}  ({summaries[n]['grid']['tp']*summaries[n]['grid']['cp']} GPUs)", n, summaries[n]["fixtures"]) for n in ORDER]
data = {fx: [(r[0], r[2][fx]["canonical_seconds"] if r[1] is None else r[2][fx]["grid_seconds"], r[1] is None) for r in rows] for fx in ("t2i_upscaled", "edit_two_refs")}
titles = {"t2i_upscaled": "T2I, 4,383 packed rows", "edit_two_refs": "Edit, 17,203 packed rows"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), facecolor=SURFACE, sharey=True)
for ax, fx in zip(axes, data):
    ax.set_facecolor(SURFACE)
    vals = data[fx]; n = len(vals); top = max(v for _, v, _ in vals)
    h = 0.55
    for i, (name, v, canon) in enumerate(vals):
        y = n - 1 - i
        ax.barh(y, v, height=h, color=NEUTRAL if canon else SERIES, linewidth=0)
        ax.text(v + top * 0.012, y, f"{v:.1f} s" if v < 100 else f"{v:.0f} s", va="center", ha="left", color=INK, fontsize=9)
    ax.set_xlim(0, top * 1.16); ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n)); ax.set_yticklabels([name for name, _, _ in vals][::-1], color=INK2)
    ax.set_title(titles[fx], loc="left", color=INK, fontsize=11)
    ax.set_xlabel("six-step loop, seconds (lower is faster)", color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
fig.suptitle("MiniMax-H3-Image on H3 TP / CP grids: every grid bitwise equal to the one-GPU canonical run",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.text(0.01, 0.005, "B200, released weights, ed68357e9; gray = Grid(1, 1) on one GPU. Each bar is one six-step trajectory.",
         color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(sys.argv[1], dpi=150, facecolor=SURFACE)
print("wrote", sys.argv[1])
