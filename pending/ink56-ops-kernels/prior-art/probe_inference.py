"""Forward batch-invariance probe of SGLang's Inkling 2 serving kernels (no backward exists) next to
the INK-56 strict ops. Runs inside the Miles image with PYTHONPATH=<rl-kernel worktree>:<this dir>.

    python probe_inference.py <tokens> <seed> out.json
"""

from __future__ import annotations

import json
import sys

import torch

import bi_harness as bh
from sglang.kernels.ops.attention.inkling2_attn import gate_sink
from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
from sglang.kernels.ops.elementwise.inkling2_loop import message_controllers
from sglang.kernels.ops.layernorm.inkling2_qk_l2_clip import qk_l2_clip_fwd_cutedsl
from rl_engine.models.inkling2.attn_res_mix import block_attention_residual_strict
from rl_engine.models.inkling2.message_gates import GateWeights, blend_cross_pass_message_strict
from rl_engine.models.inkling2.norm_clip import QK_THRESHOLD, inkling_l2_clip_strict
from rl_engine.models.inkling2.sink_gate import apply_attention_sink_gate_strict

H, HEADS, HEAD_DIM, RANK = 2304, 24, 128, 64
BF16 = torch.bfloat16
T, SEED, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
dev = "cuda"
torch.set_grad_enabled(False)


def r(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device=dev) * scale).to(dtype)


def attn_res_case(kind):
    inputs = {f"b{i}": r(T, H, dtype=BF16, scale=1 + i) for i in range(4)}
    inputs.update(partial=r(T, H, dtype=BF16), add=r(T, H, dtype=BF16))
    query = r(H)

    def fn(b0, b1, b2, b3, partial, add):
        if kind == "sglang":
            # inkling2_attn_res.block_attn_res without the cached scale_queries
            q = (query.float() * H**-0.5).view(1, H)
            return attn_res([b0, b1, b2, b3, partial], add, q, normalize_values=True)[0]
        return block_attention_residual_strict([b0, b1, b2, b3], partial, query, partial_addend=add)

    return fn, inputs


def message_case(kind):
    inputs = dict(dest=r(T, H), msg=r(T, H, scale=3.0))
    down, gain, forget = r(1, RANK, 2 * H, dtype=BF16, scale=0.02), r(1, H, RANK, dtype=BF16, scale=0.1), r(
        1, H, RANK, dtype=BF16, scale=0.1)

    def fn(dest, msg):
        if kind == "sglang":
            return message_controllers((dest,), (msg,), down, gain, forget)[0]
        return blend_cross_pass_message_strict(dest, msg, GateWeights(down[0], gain[0], forget[0]))

    return fn, inputs


def sink_case(kind):
    inputs = dict(ctx=r(T, HEADS, HEAD_DIM), lse=r(T, HEADS, scale=4.0), sinks=r(T, HEADS, dtype=BF16),
                  gate=r(T, HEADS * HEAD_DIM, dtype=BF16))

    def fn(ctx, lse, sinks, gate):
        if kind == "sglang":
            return gate_sink(ctx.view(ctx.shape[0], -1), gate, lse, sinks, output_dtype=BF16)
        return apply_attention_sink_gate_strict(ctx, lse, sinks, gate).reshape(ctx.shape[0], -1).to(BF16)

    return fn, inputs


def clip_case(kind):
    pos = torch.cat([torch.arange(T // 3), torch.arange(T - T // 3) + 8000]).to(dev)
    tau = 1.0 + 0.1 * torch.log(torch.clamp((pos + 1).float() / 8192, min=1.0))
    inputs = dict(x=r(T, HEADS, HEAD_DIM, dtype=BF16, scale=3 * QK_THRESHOLD / HEAD_DIM**0.5), tau=tau)
    scale = 1 + 0.1 * r(HEADS, HEAD_DIM)

    def fn(x, tau):
        if kind == "sglang":
            return qk_l2_clip_fwd_cutedsl(x, QK_THRESHOLD, 1e-6, scale=scale, output_scale=tau).view(x.shape)
        return inkling_l2_clip_strict(x, threshold=QK_THRESHOLD, scale=scale, output_scale=tau)

    return fn, inputs


CASES = {
    "INK-08 AttnRes": attn_res_case,
    "INK-20 message gate": message_case,
    "INK-13 sink gate": sink_case,
    "INK-07/12 q clip + tau": clip_case,
}
results = {"tokens": T, "seed": SEED, "torch": torch.__version__, "device": torch.cuda.get_device_name()}
for op, make in CASES.items():
    outs = {}
    for kind in ("sglang", "strict"):
        torch.manual_seed(SEED)
        try:
            fn, inputs = make(kind)
            probe = bh.Probe(fn, inputs, {k: 0 for k in inputs}, [], [0], seed=SEED)
            ok_f, _, fails = bh.sweep(probe, [0, T // 2, T - 1])
            outs[kind] = probe.run()[0][0]
            results[f"{op} | {kind}"] = dict(fwd_rows=ok_f, n_fails=len(fails),
                                             fails=[list(map(str, f)) for f in fails[:8]])
            print(f"{op:24s} {kind:7s} fwd-rows {ok_f} fails {len(fails)} {fails[:4]}", flush=True)
        except Exception as exc:  # report and continue
            results[f"{op} | {kind}"] = dict(error=f"{type(exc).__name__}: {exc}"[:400])
            print(f"{op:24s} {kind:7s} ERROR {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    if len(outs) == 2:
        a, b = outs["sglang"].float(), outs["strict"].float()
        results[f"{op} | sglang"]["same_bits_as_strict"] = f"{int((a == b).sum())} of {a.numel()}"
        results[f"{op} | sglang"]["max_abs_diff_vs_strict"] = float((a - b).abs().max())
        print(f"{op:24s} sglang vs strict: equal {int((a == b).sum())}/{a.numel()} "
              f"max|d| {float((a - b).abs().max()):.3g}", flush=True)
json.dump(results, open(OUT, "w"), indent=1)
