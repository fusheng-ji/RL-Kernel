"""Six-step transformer time per fixture: single-rank reference vs each 8-GPU grid (B200)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLORS = ["#9a9994", "#2a78d6", "#7fb2ea", "#c0560e", "#e8a06b", "#3d8a4d"]
R = Path(sys.argv[2])
GRIDS = [("reference", "one GPU (reference)"), ("tp1-cp8-ring", "CP8 ring"), ("tp1-cp8-ulysses", "CP8 Ulysses"),
         ("tp2-cp4-ring", "TP2 x CP4 ring"), ("tp4-cp2-ulysses", "TP4 x CP2 Ulysses"), ("tp8-cp1-ring", "TP8")]
FIX = ["t2i_square_2048", "t2i_wide_16x9", "t2i_tall_9x16", "t2i_ultrawide_21x9", "t2i_uhd_16x9",
       "t2i_example", "edit_wide_two_refs", "edit_example"]
seals = {g: json.loads((R / g / "seal.json").read_text()) for g, _ in GRIDS}

def secs(g, f):
    t = seals[g]["fixtures"][f]["timing"]
    return (t if g == "reference" else t["rank0"])["transformer"]["total"]

def label(f):
    tr = seals["reference"]["fixtures"][f]["trajectory"]["inputs"]
    h, w = tr["canvas"]["canvas"]
    return f"{f}\n{w}x{h}, {tr['layout']['sequence_length']:,} rows"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(13, 6.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
width = 0.13
for j, (g, name) in enumerate(GRIDS):
    xs = [i + (j - 2.5) * width for i in range(len(FIX))]
    ax.bar(xs, [secs(g, f) for f in FIX], width=width, color=COLORS[j], label=name, linewidth=0)
ax.set_yscale("log")
ax.set_xticks(range(len(FIX))); ax.set_xticklabels([label(f) for f in FIX], color=INK2, fontsize=8)
ax.set_ylabel("six transformer calls, seconds (log, lower is faster)", color=INK2)
ax.grid(axis="y", color=GRID, linewidth=1); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.spines["left"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
ax.legend(frameon=False, ncol=6, loc="upper left", fontsize=8.5)
fig.suptitle("MiniMax-H3-Image six-step runs on 8 B200: every grid's sealed trajectory equals the sealed single-rank reference",
             x=0.01, ha="left", color=INK, fontsize=11.5)
fig.text(0.01, 0.005, f"B200, released weights, {sys.argv[3]}; transformer time of rank 0 (all ranks run in step). Each bar is one sealed six-step trajectory.",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(sys.argv[1], dpi=150, facecolor=SURFACE)
print("wrote", sys.argv[1])
