"""QW4-17 evidence charts from the B200 tool reports (layer*.json)."""
import json, sys, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
LAYERS = [0, 1, 2, 4, 5, 6, 8, 9, 10]
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlecolor": TXT,
                     "axes.spines.top": False, "axes.spines.right": False})
R = {L: json.load(open(src / f"layer{L}.json")) for L in LAYERS}
x = range(len(LAYERS))

# accuracy: output error vs FP64 (left), final state vs FP64 and vLLM state difference (right)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5))
f = lambda L, sd, k: R[L]["vs_fp64"][sd][k]
a1.plot(x, [f(L, "float32", "decode_out_rel_err") for L in LAYERS], "o-", color=BLUE, lw=2, ms=8, label="FP32 state (lies on the dashed line)")
a1.plot(x, [f(L, "bfloat16", "decode_out_rel_err") for L in LAYERS], "s-", color=ORANGE, lw=2, ms=8, label="BF16 state")
a1.plot(x, [R[L]["vs_fp64"]["bf16_rounding_of_fp64_rel_err"] for L in LAYERS], "--", color=GRAY, lw=1.5,
        label="BF16 rounding of the FP64 output")
a1.set_title("Decode output error vs FP64 (64 steps after a 448-token prefill)", fontsize=10, loc="left")
a1.set_ylabel("relative error")
a2.plot(x, [f(L, "float32", "final_state_rel_err") for L in LAYERS], "o-", color=BLUE, lw=2, ms=8, label="RL-Kernel, FP32 state, vs FP64")
a2.plot(x, [f(L, "bfloat16", "final_state_rel_err") for L in LAYERS], "s-", color=ORANGE, lw=2, ms=8, label="RL-Kernel, BF16 state, vs FP64")
a2.plot(x, [R[L]["vllm_decode"]["float32"]["final_state_rel_diff"] for L in LAYERS], "o:", color=BLUE, lw=1.5, ms=6, mfc="white",
        label="vLLM 0.33 vs RL-Kernel, FP32 state")
a2.plot(x, [R[L]["vllm_decode"]["bfloat16"]["final_state_rel_diff"] for L in LAYERS], "s:", color=ORANGE, lw=1.5, ms=6, mfc="white",
        label="vLLM 0.33 vs RL-Kernel, BF16 state")
a2.set_title("Final state after 64 decode steps", fontsize=10, loc="left")
a2.set_ylabel("relative difference")
for ax in (a1, a2):
    ax.set_yscale("log"); ax.set_xticks(list(x), [str(L) for L in LAYERS]); ax.set_xlabel("GDN layer")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.suptitle("Qwen4-35B-A3B GDN decode accuracy, real weights, B200", x=0.01, ha="left", color=TXT, fontsize=11)
fig.tight_layout(); fig.savefig(out / "qw4_17_accuracy_b200.png", dpi=150)

# timing: layer 0 tool run
rows = R[0]["timing"]["rows"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, sd in zip(axes, ("float32", "bfloat16")):
    rr = [r for r in rows if r["state"] == sd]; B = [r["batch"] for r in rr]
    for k, c, m, lab in (("decode_inplace_ms", BLUE, "o", "gated_delta_rule_decode_ (in place)"),
                         ("vllm_packed_decode_ms", AQUA, "s", "vLLM 0.33 packed decode"),
                         ("recurrent_functional_ms", GRAY, "^", "gated_delta_rule_recurrent (copies the bank)")):
        ax.plot(B, [r[k] for r in rr], m + "-", color=c, lw=2, ms=8, label=lab)
    ax.set_xscale("log", base=2); ax.set_xticks(B, [str(b) for b in B]); ax.set_ylim(0, None)
    ax.set_title(f"{'FP32' if sd == 'float32' else 'BF16'} state", fontsize=10, loc="left")
    ax.set_xlabel("sequences per decode step (513-slot bank)"); ax.grid(axis="y", color=GRID, lw=0.8)
axes[0].set_ylabel("ms per step"); axes[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Qwen4-35B-A3B GDN decode step time, B200, one layer", x=0.01, ha="left", color=TXT, fontsize=11)
fig.tight_layout(); fig.savefig(out / "qw4_17_timing_b200.png", dpi=150)
print("ok")
