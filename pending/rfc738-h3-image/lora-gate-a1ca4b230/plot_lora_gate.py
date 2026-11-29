"""Gradient norms per group through the six PDD steps (single GPU, released weights) and the
time of one training step on each H3 grid (B200). Every grid's gradients equal Grid(1, 1) bit for bit.

usage: python plot_lora_gate.py out.png <evidence dir>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
# categorical slots 1-7 (validated: light mode, adjacent CVD >= 9.1, normal >= 19.6; contrast WARN -> direct labels)
GROUPS = [
    ("lora_A", "LoRA A (50 blocks x 6 targets)", "#2a78d6"),
    ("lora_B", "LoRA B", "#eb6834"),
    ("block_shards", "projection shards, blocks 0 and 49", "#1baf7a"),
    ("boundary", "boundary (proj_in, text projection)", "#eda100"),
    ("image_rows", "input image rows", "#e87ba4"),
    ("pdd_head", "the step's PDD head", "#008300"),
    ("prompt_embeds", "input prompt embeddings", "#6250d6"),
]
root = Path(sys.argv[2])
canon = json.loads((root / "canonical" / "summary.json").read_text())
grids = ["tp2-cp1-ring", "tp1-cp2-ring", "tp1-cp2-ulysses", "tp1-cp3-ring", "tp1-cp4-ring", "tp2-cp2-ring", "tp4-cp2-ring"]
label = {
    "canonical": "Grid(1, 1), 1 GPU",
    "tp2-cp1-ring": "TP2",
    "tp1-cp2-ring": "CP2 ring",
    "tp1-cp2-ulysses": "CP2 Ulysses",
    "tp1-cp3-ring": "CP3 ring",
    "tp1-cp4-ring": "CP4 ring",
    "tp2-cp2-ring": "TP2 x CP2 ring",
    "tp4-cp2-ring": "TP4 x CP2 ring",
}
summ = {g: json.loads((root / "grids" / g / "summary.json").read_text()) for g in grids}
summ["canonical"] = canon
rows = ["canonical"] + grids

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
fig = plt.figure(figsize=(13, 8.2), facecolor=SURFACE)
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1, 1], hspace=0.42, wspace=0.95)


def style(ax, ygrid=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# top: norms per group, t2i six steps (lines) and edit steps 0 / 5 (dots)
for col, (fx, steps, title) in enumerate([
    ("t2i_upscaled", [0, 1, 2, 3, 4, 5], "t2i_upscaled (768 x 1024, 4,383 rows): all six steps"),
    ("edit_two_refs", [0, 5], "edit_two_refs (2048 x 2048, 2 references, 17,203 rows): steps 0 and 5"),
]):
    ax = fig.add_subplot(gs[0, col])
    style(ax)
    data = canon["fixtures"][fx]["steps"]
    ends = []
    for key, name, c in GROUPS:
        ys = [data[str(s)]["norms"][key] for s in steps]
        ax.plot(steps, ys, color=c, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ends.append([ys[-1], name, c])
    ax.set_yscale("log")
    ax.set_ylim(60, 80000)
    ax.set_xticks(steps)
    ax.set_xticklabels([f"step {s}" for s in steps])
    ax.set_xlim(-0.3, 5.3)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    if col == 0:
        ax.set_ylabel("L2 norm of the group's gradients (log)", color=INK2)
    # direct labels at the right end, spread so they do not collide (log space)
    ends.sort()
    placed = []
    import math
    for y, name, c in ends:
        ly = math.log10(y)
        if placed and ly - placed[-1] < 0.16:
            ly = placed[-1] + 0.16
        placed.append(ly)
        ax.annotate(name, (steps[-1], y), xytext=(5.75, 10 ** ly),
                    textcoords="data", va="center", ha="left", fontsize=8.2, color=INK,
                    arrowprops=dict(arrowstyle="-", color=c, linewidth=1, relpos=(0, 0.5), shrinkA=2, shrinkB=5), annotation_clip=False)

# bottom: seconds per training step on each grid (steady step 5)
for col, (fx, title) in enumerate([("t2i_upscaled", "t2i_upscaled, one training step (step 5)"),
                                   ("edit_two_refs", "edit_two_refs, one training step (step 5)")]):
    ax = fig.add_subplot(gs[1, col])
    style(ax, ygrid=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    secs = [summ[g]["fixtures"][fx]["steps"]["5"]["seconds"] for g in rows]
    ranks = [summ[g]["environment"]["world_size"] if g != "canonical" else 1 for g in rows]
    ys = list(range(len(rows)))[::-1]
    colors = ["#52514e" if g == "canonical" else "#2a78d6" for g in rows]
    ax.barh(ys, secs, height=0.62, color=colors, linewidth=0)
    for y, s, g, n in zip(ys, secs, rows, ranks):
        tag = "reference" if g == "canonical" else f"{n} ranks, all bitwise"
        ax.text(s + max(secs) * 0.015, y, f"{s:.1f} s  ({tag})", va="center", ha="left", fontsize=8.2, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([label[g] for g in rows], color=INK)
    ax.set_xlim(0, max(secs) * 1.55)
    ax.set_xlabel("seconds", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=10)

fig.suptitle("h3_image_lora_gradient_gate: LoRA and selected full-parameter gradients through the image PDD heads (B200, released weights)",
             x=0.01, ha="left", color=INK, fontsize=11.5)
fig.text(0.01, 0.012,
         "671 gradient tensors per step, all finite and nonzero; on every grid each rank's gradients equal its cut of the Grid(1, 1) gradients bit for bit "
         "(1,600 rank checks, none false).\nTraining velocity = rollout of the same LoRA under no_grad; base weights frozen; blocks checkpointed. "
         "Grey: the single-GPU reference; blue: H3 grids.",
         color=INK2, fontsize=8.2)
fig.subplots_adjust(left=0.1, right=0.8, top=0.91, bottom=0.12)
fig.savefig(sys.argv[1], dpi=150, facecolor=SURFACE)
print("wrote", sys.argv[1])
