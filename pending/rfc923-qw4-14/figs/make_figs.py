"""QW4-14 evidence charts: real-weight conv accuracy (layer*.json) and the forward tile sweep (sweep.json)."""
import json, sys, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, sweep, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
LAYERS = [0, 1, 2, 4, 5, 6, 8, 9, 10]
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlecolor": TXT,
                     "axes.spines.top": False, "axes.spines.right": False})
R = {L: json.load(open(src / f"layer{L}.json")) for L in LAYERS}
x = list(range(len(LAYERS)))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5))
a1.plot(x, [R[L]["conv"]["rel_err_vs_fp64"] * 1e3 for L in LAYERS], "o-", color=BLUE, lw=2, ms=8,
        label="RL-Kernel conv (= vLLM 0.33 conv, bitwise)")
a1.plot(x, [R[L]["conv"]["bf16_rounding_of_fp64_rel_err"] * 1e3 for L in LAYERS], "--", color=GRAY, lw=1.5,
        label="BF16 rounding of the FP64 output")
a1.set_ylim(0, 3); a1.set_ylabel("relative error (×1e-3)")
a1.set_title("Forward: conv + SiLU vs FP64, 512 tokens × 8192 channels", fontsize=10, loc="left")
for k, c, m, lab in (("x", BLUE, "o", "dx"), ("weight", ORANGE, "s", "dweight"), ("conv_state", AQUA, "^", "d conv_state")):
    b = lambda L: R[L]["conv"]["backward"]
    a2.plot(x, [100 * (b(L)["rel_err_vs_fp64"][k] / b(L)["bf16_rounding_of_fp64_rel_err"][k] - 1) for L in LAYERS],
            m + "-", color=c, lw=2, ms=8, label=lab)
a2.axhline(0, color=GRAY, lw=1.5, ls="--")
a2.set_ylabel("excess over BF16 rounding of FP64 (%)")
a2.set_title("Backward (BF16, 256 tokens): excess error", fontsize=10, loc="left")
for ax in (a1, a2):
    ax.set_xticks(x, [str(L) for L in LAYERS]); ax.set_xlabel("GDN layer"); ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.suptitle("Qwen4-35B-A3B GDN causal conv accuracy, real weights, B200", x=0.01, ha="left", color=TXT, fontsize=11)
fig.tight_layout(); fig.savefig(out / "qw4_14_conv_accuracy_b200.png", dpi=150)

S = json.load(open(sweep))
shapes = ["T4096_C8192", "T4096_C2048", "T16384_C8192", "T16384_C2048"]
lbl = [s.replace("T", "").replace("_C", " tok × ") + " ch" for s in shapes]
before = [S[s]["BC128_w4"][0] for s in shapes]; after = [S[s]["BC32_w8"][0] for s in shapes]
vl = [S[s]["vllm_fn_ms"] for s in shapes]
fig, ax = plt.subplots(figsize=(9, 4.4)); w = 0.26
xs = range(len(shapes))
for off, vals, c, lab in ((-w, before, GRAY, "forward kernel, before (128 ch × 4 warps)"),
                          (0, after, BLUE, "forward kernel, this PR (32 ch × 8 warps)"),
                          (w, vl, AQUA, "vLLM 0.33 causal_conv1d_fn (whole call)")):
    bars = ax.bar([i + off for i in xs], vals, w - 0.02, color=c, label=lab)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, color=TXT2, padding=2)
ax.set_xticks(list(xs), lbl); ax.set_ylabel("ms"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Qwen4 GDN forward conv time, B200 (every tile config bitwise equal)", fontsize=11, loc="left", color=TXT)
fig.tight_layout(); fig.savefig(out / "qw4_14_conv_tiles_b200.png", dpi=150)
print("ok")
