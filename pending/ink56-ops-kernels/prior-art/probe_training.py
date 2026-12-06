"""Batch-invariance probe of the existing Inkling 2 training-side implementations (Miles + TorchTitan)
next to the INK-56 strict ops. Runs inside the Miles image with PYTHONPATH=<rl-kernel worktree>:<this dir>.

    python probe_training.py <tokens> <seed> out.json

For every candidate: forward rows and per-row input gradients bitwise identical when a row runs alone,
at the front / middle / back of batches of every size 1..9, 2^k-1, 2^k, 2^k+1 .. tokens, and in a
reversed batch (bi_harness.sweep); parameter gradients identical on a repeated run; and how many output
elements equal the strict op's bits.
"""

from __future__ import annotations

import json
import sys

import torch

import bi_harness as bh
from miles.backends.torchtitan_utils.models.inkling2 import layers as ML
from torchtitan.ops.scatter_add import deterministic_scatter_add
from rl_engine.models.inkling2.attn_res_mix import block_attention_residual_strict
from rl_engine.models.inkling2.expert_merge import merge_expert_rows_strict
from rl_engine.models.inkling2.message_gates import GateWeights, blend_cross_pass_message_strict
from rl_engine.models.inkling2.norm_clip import QK_THRESHOLD, inkling_l2_clip_strict
from rl_engine.models.inkling2.relative_bias import project_relative_logits_strict
from rl_engine.models.inkling2.sink_gate import apply_attention_sink_gate_strict

H, HEADS, HEAD_DIM, D_REL, EXTENT, RANK, TOPK, EXPERTS = 2304, 24, 128, 16, 1024, 64, 8, 64
BF16 = torch.bfloat16
T, SEED, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
torch.manual_seed(SEED)
dev = "cuda"


def r(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device=dev) * scale).to(dtype)


# ---- candidate definitions: name -> (fn, inputs, row_dims, grad_names, out_row_dims)
def attn_res(kind):
    blocks = {f"b{i}": r(T, H, dtype=BF16, scale=1 + i) for i in range(4)}
    inputs = dict(blocks, partial=r(T, H, dtype=BF16), add=r(T, H, dtype=BF16), query=r(H))

    def fn(b0, b1, b2, b3, partial, add, query):
        if kind == "miles":
            return ML.block_attn_res([b0, b1, b2, b3], partial, query, partial_addend=add)
        return block_attention_residual_strict([b0, b1, b2, b3], partial, query, partial_addend=add)

    rows = {k: 0 for k in inputs if k != "query"}
    return fn, inputs, rows, list(inputs), [0]


def message_gate(kind):
    inputs = dict(dest=r(T, H), msg=r(T, H, scale=3.0), down=r(RANK, 2 * H, scale=0.02),
                  gain=r(H, RANK, scale=0.1), forget=r(H, RANK, scale=0.1))

    def fn(dest, msg, down, gain, forget):
        if kind == "miles":
            # MessageController.forward (layers.py), with the module's parameters passed in.
            normalized = ML._rms_normalize(torch.stack((dest.float(), msg.float()), dim=1))
            hidden = torch.nn.functional.linear(normalized.flatten(1).bfloat16(), down.bfloat16())
            g = torch.nn.functional.linear(hidden, gain.bfloat16()).float()
            f = torch.nn.functional.linear(hidden, forget.bfloat16()).float()
            return (1.0 - torch.tanh(f)) * dest.float() + torch.tanh(g) * msg.float()
        return blend_cross_pass_message_strict(dest, msg, GateWeights(down, gain, forget))

    return fn, inputs, {"dest": 0, "msg": 0}, list(inputs), [0]


def sink_gate(kind):
    inputs = dict(ctx=r(T, HEADS, HEAD_DIM, dtype=BF16), lse=r(T, HEADS, scale=4.0),
                  sinks=r(T, HEADS, dtype=BF16), gate=r(T, HEADS * HEAD_DIM, dtype=BF16))

    def fn(ctx, lse, sinks, gate):
        if kind == "miles":
            # Inkling2Attention.forward (layers.py), the two lines after relative_attention.
            sink_scale = torch.sigmoid(lse.float() - sinks.float())
            return ctx * torch.sigmoid(gate.float()).view_as(ctx) * sink_scale.unsqueeze(-1)
        return apply_attention_sink_gate_strict(ctx, lse, sinks, gate)

    return fn, inputs, {k: 0 for k in inputs}, ["ctx", "gate"], [0]


def relative(kind):
    inputs = dict(rel=r(T, HEADS, D_REL, dtype=BF16), w=r(D_REL, EXTENT))

    def fn(rel, w):
        if kind == "miles":
            return torch.einsum("thd,de->the", rel, w.to(rel.dtype))  # RelLogitsProj.forward
        return project_relative_logits_strict(rel, w)

    return fn, inputs, {"rel": 0}, ["rel", "w"], [0]


def q_clip(kind):
    pos = torch.cat([torch.arange(T // 3), torch.arange(T - T // 3) + 8000]).to(dev)
    tau = 1.0 + 0.1 * torch.log(torch.clamp((pos + 1).float() / 8192, min=1.0))  # PackedDocs.build
    inputs = dict(x=r(T, HEADS, HEAD_DIM, dtype=BF16, scale=3 * QK_THRESHOLD / HEAD_DIM**0.5),
                  tau=tau, pos=pos, scale=1 + 0.1 * r(HEADS, HEAD_DIM))

    def fn(x, tau, pos, scale):
        if kind == "miles":
            # QKL2Clip.forward (layers.py) with learnable_scale and output_scale_T = tau.
            value = x.float() * scale.float()
            norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
            out = (value * (QK_THRESHOLD / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)
            return (out.float() * tau.view(-1, 1, 1)).to(x.dtype)
        return inkling_l2_clip_strict(x, threshold=QK_THRESHOLD, scale=scale, positions=pos)

    return fn, inputs, {"x": 0, "tau": 0, "pos": 0}, ["x", "scale"], [0]


def merge(kind):
    experts = torch.stack([torch.randperm(EXPERTS, device=dev)[:TOPK] for _ in range(T)])
    inputs = dict(rows=r(T, TOPK, H, dtype=BF16), scores=torch.rand(T, TOPK, device=dev), experts=experts)

    def fn(rows, scores, experts):
        n = rows.shape[0]
        order = torch.sort(experts.reshape(-1), stable=True).indices  # expert-sorted grouped layout
        grouped = rows.reshape(n * TOPK, H)[order]
        if kind == "torchtitan":
            # LocalTokenDispatcher._score_and_scatter_add (token_dispatcher.py)
            token_idx = order // TOPK
            weighted = (grouped * scores.reshape(-1)[order].reshape(-1, 1).to(torch.float32)).to(grouped.dtype)
            out = torch.zeros(n, H, device=dev, dtype=BF16)
            return deterministic_scatter_add(out, token_idx.reshape(-1, 1).expand(-1, H), weighted)
        source_to_grouped = torch.empty_like(order)
        source_to_grouped[order] = torch.arange(order.numel(), device=dev)
        return merge_expert_rows_strict(grouped, source_to_grouped.view(n, TOPK), route_weights=scores,
                                        validate_permutation=False)

    return fn, inputs, {k: 0 for k in inputs}, ["rows", "scores"], [0]


CANDIDATES = {
    "INK-08 AttnRes": (attn_res, "miles"),
    "INK-20 message gate": (message_gate, "miles"),
    "INK-13 sink gate": (sink_gate, "miles"),
    "INK-11 relative projection": (relative, "miles"),
    "INK-07/12 q clip + tau": (q_clip, "miles"),
    "INK-28 expert merge": (merge, "torchtitan"),
}

results = {"tokens": T, "seed": SEED, "torch": torch.__version__, "device": torch.cuda.get_device_name()}
for op, (make, ext) in CANDIDATES.items():
    for kind in (ext, "strict"):
        torch.manual_seed(SEED)
        fn, inputs, rows, grads, out_dims = make(kind)
        grads = [g for g in grads if inputs[g].is_floating_point()]
        probe = bh.Probe(fn, inputs, rows, grads, out_dims, seed=SEED)
        ok_f, ok_g, fails = bh.sweep(probe, [0, T // 2, T - 1])
        full_out, g1 = probe.run()
        _, g2 = probe.run()
        shared = [k for k in grads if k not in rows]
        repeat = all(torch.equal(g1[k], g2[k]) for k in shared if g1[k] is not None) if shared else None
        results[f"{op} | {kind}"] = dict(
            fwd_rows=ok_f, rowgrad_rows=ok_g, param_repeat=repeat, fails=[list(map(str, f)) for f in fails[:8]],
            n_fails=len(fails), out=full_out[0],
        )
        print(f"{op:28s} {kind:10s} fwd-rows {ok_f} row-grad {ok_g} param-repeat {repeat} fails {len(fails)}",
              flush=True)
    a, b = results[f"{op} | {ext}"]["out"].float(), results[f"{op} | strict"]["out"].float()
    results[f"{op} | {ext}"]["same_bits_as_strict"] = f"{int((a == b).sum())} of {a.numel()}"
    results[f"{op} | {ext}"]["max_abs_diff_vs_strict"] = float((a - b).abs().max())
    print(f"{op:28s} {ext} vs strict: equal {int((a == b).sum())}/{a.numel()} max|d| {float((a - b).abs().max()):.3g}")
for v in results.values():
    if isinstance(v, dict):
        v.pop("out", None)
json.dump(results, open(OUT, "w"), indent=1)
