"""Forward accuracy of the strict ops, Miles' training implementation and SGLang's serving kernels
against an FP64 golden of the same formula (the golden keeps the BF16 roundings the model itself
specifies: the message-gate down projection input, hidden and gain/forget logits, the clip output
before tau).

    python accuracy.py <tokens> out.json
"""

from __future__ import annotations

import json
import sys

import torch

from miles.backends.torchtitan_utils.models.inkling2 import layers as ML
from sglang.kernels.ops.attention.inkling2_attn import gate_sink
from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
from sglang.kernels.ops.elementwise.inkling2_loop import message_controllers
from sglang.kernels.ops.layernorm.inkling2_qk_l2_clip import qk_l2_clip_fwd_cutedsl
from torchtitan.ops.scatter_add import deterministic_scatter_add
from rl_engine.models.inkling2.attn_res_mix import block_attention_residual_strict
from rl_engine.models.inkling2.expert_merge import merge_expert_rows_strict
from rl_engine.models.inkling2.message_gates import GateWeights, blend_cross_pass_message_strict
from rl_engine.models.inkling2.norm_clip import QK_THRESHOLD, inkling_l2_clip_strict
from rl_engine.models.inkling2.relative_bias import project_relative_logits_strict
from rl_engine.models.inkling2.sink_gate import apply_attention_sink_gate_strict

H, HEADS, HEAD_DIM, D_REL, EXTENT, RANK, TOPK, EXPERTS = 2304, 24, 128, 16, 1024, 64, 8, 64
BF16, F64 = torch.bfloat16, torch.float64
T, OUT = int(sys.argv[1]), sys.argv[2]
dev = "cuda"
torch.manual_seed(0)
torch.set_grad_enabled(False)


def r(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device=dev) * scale).to(dtype)


def err(out, gold):
    d = (out.to(F64) - gold).abs()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), max_rel=float(d.max() / gold.abs().max()),
                exact_frac=float((d == 0).double().mean()))


res = {"tokens": T, "device": torch.cuda.get_device_name(), "torch": torch.__version__}

# INK-08 AttnRes
blocks = [r(T, H, dtype=BF16, scale=1 + i) for i in range(4)]
partial, add, query = r(T, H, dtype=BF16), r(T, H, dtype=BF16), r(H)
v = torch.stack([*(b.to(F64) for b in blocks), partial.to(F64) + add.to(F64)])
inv = torch.rsqrt(v.square().mean(-1) + 1e-6)
p = torch.softmax(torch.einsum("ntd,d,nt->tn", v, query.to(F64) * H**-0.5, inv), -1)
gold = torch.einsum("tn,ntd->td", p, v * inv.unsqueeze(-1))
res["INK-08 AttnRes"] = {
    "strict": err(block_attention_residual_strict(blocks, partial, query, partial_addend=add), gold),
    "miles": err(ML.block_attn_res(blocks, partial, query, partial_addend=add), gold),
    "sglang": err(attn_res([*blocks, partial], add, (query * H**-0.5).view(1, H), normalize_values=True)[0], gold),
}

# INK-20 message gate (BF16 weights, as SGLang requires)
dest, msg = r(T, H), r(T, H, scale=3.0)
down, gain, forget = r(RANK, 2 * H, dtype=BF16, scale=0.02), r(H, RANK, dtype=BF16, scale=0.1), r(H, RANK, dtype=BF16, scale=0.1)
pair = torch.stack((dest.to(F64), msg.to(F64)), 1)
normed = (pair * torch.rsqrt(pair.square().mean(-1, keepdim=True) + 1e-6)).to(BF16).to(F64).flatten(1)
hidden = (normed @ down.to(F64).T).to(BF16).to(F64)
# F.linear in Miles' MessageController returns BF16 gain/forget logits: keep that rounding.
gl, fl = (hidden @ gain.to(F64).T).to(BF16).to(F64), (hidden @ forget.to(F64).T).to(BF16).to(F64)
gold = (1 - torch.tanh(fl)) * dest.to(F64) + torch.tanh(gl) * msg.to(F64)


def miles_gate(d, m):
    n = ML._rms_normalize(torch.stack((d.float(), m.float()), dim=1))
    h = torch.nn.functional.linear(n.flatten(1).bfloat16(), down)
    return (1.0 - torch.tanh(torch.nn.functional.linear(h, forget).float())) * d + torch.tanh(
        torch.nn.functional.linear(h, gain).float()) * m


res["INK-20 message gate"] = {
    "strict": err(blend_cross_pass_message_strict(dest, msg, GateWeights(down, gain, forget)), gold),
    "miles": err(miles_gate(dest, msg), gold),
    "sglang": err(message_controllers((dest,), (msg,), down[None], gain[None], forget[None])[0], gold),
}

# INK-13 sink gate (FP32 context, BF16 output for all three)
ctx, lse, sinks, gate = r(T, HEADS, HEAD_DIM), r(T, HEADS, scale=4.0), r(T, HEADS, dtype=BF16), r(T, HEADS * HEAD_DIM, dtype=BF16)
gold = (ctx.to(F64) * torch.sigmoid(gate.to(F64)).view_as(ctx) * torch.sigmoid(lse.to(F64) - sinks.to(F64)).unsqueeze(-1)).flatten(1)
miles = ctx * torch.sigmoid(gate.float()).view_as(ctx) * torch.sigmoid(lse.float() - sinks.float()).unsqueeze(-1)
res["INK-13 sink gate"] = {
    "strict": err(apply_attention_sink_gate_strict(ctx, lse, sinks, gate).flatten(1).to(BF16), gold),
    "miles": err(miles.flatten(1).to(BF16), gold),
    "sglang": err(gate_sink(ctx.flatten(1), gate, lse, sinks, output_dtype=BF16), gold),
}

# INK-11 relative projection (Miles casts the FP32 weight to BF16)
rel, w = r(T, HEADS, D_REL, dtype=BF16), r(D_REL, EXTENT)
gold = torch.einsum("thd,de->the", rel.to(F64), w.to(F64))
res["INK-11 relative projection"] = {
    "strict": err(project_relative_logits_strict(rel, w), gold),
    "strict exact=False": err(project_relative_logits_strict(rel, w, exact=False), gold),
    "miles": err(torch.einsum("thd,de->the", rel, w.to(rel.dtype)), gold),
}

# INK-07/12 q clip with scale and tau
pos = torch.cat([torch.arange(T // 3), torch.arange(T - T // 3) + 8000]).to(dev)
tau = 1.0 + 0.1 * torch.log(torch.clamp((pos + 1).float() / 8192, min=1.0))
x, scale = r(T, HEADS, HEAD_DIM, dtype=BF16, scale=3 * QK_THRESHOLD / HEAD_DIM**0.5), 1 + 0.1 * r(HEADS, HEAD_DIM)
val = x.to(F64) * scale.to(F64)
gold = val * (QK_THRESHOLD / (val.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0) * tau.to(F64).view(-1, 1, 1)
value = x.float() * scale
mo = (value * (QK_THRESHOLD / (torch.linalg.vector_norm(value, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(BF16)
res["INK-07/12 q clip + tau"] = {
    "strict": err(inkling_l2_clip_strict(x, threshold=QK_THRESHOLD, scale=scale, output_scale=tau), gold),
    "miles": err((mo.float() * tau.view(-1, 1, 1)).to(BF16), gold),
    "sglang": err(qk_l2_clip_fwd_cutedsl(x, QK_THRESHOLD, 1e-6, scale=scale, output_scale=tau).view(x.shape), gold),
}

# INK-28 expert merge
experts = torch.stack([torch.randperm(EXPERTS, device=dev)[:TOPK] for _ in range(T)])
rows, scores = r(T, TOPK, H, dtype=BF16), torch.rand(T, TOPK, device=dev)
gold = (rows.to(F64) * scores.to(F64).unsqueeze(-1)).sum(1)
order = torch.sort(experts.reshape(-1), stable=True).indices
grouped = rows.reshape(-1, H)[order]
s2g = torch.empty_like(order)
s2g[order] = torch.arange(order.numel(), device=dev)
weighted = (grouped * scores.reshape(-1)[order].reshape(-1, 1)).to(BF16)
tt = deterministic_scatter_add(torch.zeros(T, H, device=dev, dtype=BF16), (order // TOPK).reshape(-1, 1).expand(-1, H), weighted)
res["INK-28 expert merge"] = {
    "strict": err(merge_expert_rows_strict(grouped, s2g.view(T, TOPK), route_weights=scores, validate_permutation=False), gold),
    "torchtitan": err(tt, gold),
}
for op, d in res.items():
    if isinstance(d, dict):
        for k, e in d.items():
            print(f"{op:28s} {k:20s} max_rel {e['max_rel']:.3e} mean_abs {e['mean_abs']:.3e}")
json.dump(res, open(OUT, "w"), indent=1)
