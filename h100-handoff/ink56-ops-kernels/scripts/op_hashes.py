# SPDX-License-Identifier: Apache-2.0
"""K3: per-op output/gradient sha256, reference parity and row invariance.

Inputs are drawn on the CPU from a seeded generator and then moved to the
GPU, so every device sees the same input bits. For each op and token count
it records the sha256 of the strict forward output and of every gradient,
whether the forward equals the PyTorch reference bit for bit, the max
absolute difference to the reference, and whether the first rows of a
larger call equal a smaller call (row invariance).

Run it twice in separate processes; the two JSON files must be identical
apart from the ``meta`` block.

    python op_hashes.py --out hashes.json
"""

from __future__ import annotations

import argparse
import hashlib
import json

import torch

from rl_engine.models.inkling2.attn_res_mix import (
    block_attention_residual,
    block_attention_residual_multi_strict,
    block_attention_residual_strict,
)
from rl_engine.models.inkling2.expert_merge import (
    merge_expert_rows,
    merge_expert_rows_strict,
    update_block_residual,
    update_block_residual_strict,
)
from rl_engine.models.inkling2.log_scaling import full_attention_tau
from rl_engine.models.inkling2.message_gates import (
    GateWeights,
    blend_cross_pass_message,
    blend_cross_pass_message_rmsnorm_strict,
    blend_cross_pass_message_strict,
)
from rl_engine.models.inkling2.norm_clip import (
    QK_THRESHOLD,
    REL_THRESHOLD,
    inkling_l2_clip,
    inkling_l2_clip_strict,
    inkling_rmsnorm_tree_reference,
    inkling_rmsnorm_tree_strict,
)
from rl_engine.models.inkling2.relative_bias import (
    project_relative_logits,
    project_relative_logits_strict,
)
from rl_engine.models.inkling2.sink_gate import (
    apply_attention_sink_gate,
    apply_attention_sink_gate_strict,
)

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, D_REL, EXTENT = 2304, 24, 8, 128, 16, 1024
TOKENS = (1, 333, 4096)
PREFIX = 333  # rows compared between the 333- and 4096-token calls


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


class _Rand:
    def __init__(self, seed: int):
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, *shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, generator=self.g) * scale).to(dtype).cuda()


def _cases(tokens: int):
    """(name, strict, reference, inputs, grad_out, bitwise_expected)."""
    bf16 = torch.bfloat16
    r = _Rand(1000 + tokens)
    srcs = [r(tokens, HIDDEN, dtype=bf16, scale=1 + i) for i in range(5)]
    add, q = r(tokens, HIDDEN, dtype=bf16), r(HIDDEN)
    yield (
        "INK-08 attn_res_mix",
        lambda *a: block_attention_residual_strict(a[:4], a[4], a[6], partial_addend=a[5]),
        lambda *a: block_attention_residual(a[:4], a[4], a[6], partial_addend=a[5]),
        (*srcs, add, q),
        r(tokens, HIDDEN),
        True,
    )
    dest, msg = r(tokens, HIDDEN), r(tokens, HIDDEN, scale=3.0)
    down, gain, forget = (
        r(64, 2 * HIDDEN, scale=0.02),
        r(HIDDEN, 64, scale=0.1),
        r(HIDDEN, 64, scale=0.1),
    )
    yield (
        "INK-20 message_gate",
        lambda d, m, a, b, c: blend_cross_pass_message_strict(d, m, GateWeights(a, b, c)),
        lambda d, m, a, b, c: blend_cross_pass_message(d, m, GateWeights(a, b, c)),
        (dest, msg, down, gain, forget),
        r(tokens, HIDDEN),
        False,
    )
    ctx, lse = r(tokens, HEADS, HEAD_DIM, dtype=bf16), r(tokens, HEADS, scale=4.0)
    sink, gate = r(tokens, HEADS, dtype=bf16), r(tokens, HEADS * HEAD_DIM, dtype=bf16)
    yield (
        "INK-13 sink_gate",
        apply_attention_sink_gate_strict,
        apply_attention_sink_gate,
        (ctx, lse, sink, gate),
        r(tokens, HEADS, HEAD_DIM),
        True,
    )
    rel, rel_w = r(tokens, HEADS, D_REL, dtype=bf16), r(D_REL, EXTENT)
    rel_grad = r(tokens, HEADS, EXTENT, dtype=bf16)
    yield (
        "INK-11 relative_projection",
        project_relative_logits_strict,
        project_relative_logits,
        (rel, rel_w),
        rel_grad,
        True,
    )
    yield (
        "INK-11 relative_projection exact=False",
        lambda a, b: project_relative_logits_strict(a, b, exact=False),
        project_relative_logits,
        (rel, rel_w),
        rel_grad,
        False,
    )
    pos = torch.cat([torch.arange(tokens // 3), torch.arange(tokens - tokens // 3) + 8000]).cuda()
    tau = full_attention_tau(pos)
    for name, heads, dim, thr, learnable, full in (
        ("INK-07/12 q_clip full layer", HEADS, HEAD_DIM, QK_THRESHOLD, True, True),
        ("INK-07 k_clip", KV_HEADS, HEAD_DIM, QK_THRESHOLD, False, False),
        ("INK-07/12 rel_clip full layer", HEADS, D_REL, REL_THRESHOLD, True, True),
    ):
        x = r(tokens, heads, dim, dtype=bf16, scale=3 * thr / dim**0.5)
        scale = (1 + 0.1 * r(heads, dim)) if learnable else None
        p = pos if full else None
        t = tau if full else None

        def strict(xx, *s, _thr=thr, _p=p):
            return inkling_l2_clip_strict(
                xx, threshold=_thr, scale=s[0] if s else None, positions=_p
            )

        def ref(xx, *s, _thr=thr, _t=t):
            return inkling_l2_clip(xx, threshold=_thr, scale=s[0] if s else None, output_scale=_t)

        inputs = (x,) + ((scale,) if learnable else ())
        yield (name, strict, ref, inputs, r(tokens, heads, dim, dtype=bf16), True)
    rows = r(tokens * 8, HIDDEN, dtype=bf16)
    perm = torch.randperm(tokens * 8, generator=r.g).view(tokens, 8).cuda()
    weights = torch.rand(tokens, 8, generator=r.g).cuda()
    yield (
        "INK-28 merge_expert_rows",
        lambda a, w: merge_expert_rows_strict(a, perm, route_weights=w, validate_permutation=False),
        lambda a, w: merge_expert_rows(a, perm, route_weights=w),
        (rows, weights),
        r(tokens, HIDDEN, dtype=bf16),
        True,
    )
    p3 = [r(tokens, HIDDEN, dtype=bf16) for _ in range(3)]
    yield (
        "INK-28 update_block_residual",
        lambda a, b, c: update_block_residual_strict(a, b, c, block_boundary=False),
        lambda a, b, c: update_block_residual(a, b, c, block_boundary=False),
        tuple(p3),
        r(tokens, HIDDEN, dtype=bf16),
        True,
    )
    # INK-56 O3: multi-query AttnRes, fused fixed-tree RMSNorm, BF16 output.
    qs = [r(HIDDEN) for _ in range(4)]
    nws = [1 + 0.1 * r(HIDDEN) for _ in range(4)]

    def tree_norm(x, w):
        return inkling_rmsnorm_tree_reference(x, w, eps=1e-6, out_dtype=bf16)

    def multi3(*a):
        outs = block_attention_residual_multi_strict(
            a[:4], a[4], qs[:3], partial_addend=a[5], rmsnorm=True, rmsnorm_weights=nws[:3]
        )
        return torch.stack(outs, dim=1)

    def multi3_ref(*a):
        mixes = [block_attention_residual(a[:4], a[4], q, partial_addend=a[5]) for q in qs[:3]]
        return torch.stack([tree_norm(m, w) for m, w in zip(mixes, nws, strict=False)], dim=1)

    yield (
        "O3 attn_res.input x3 + rmsnorm",
        multi3,
        multi3_ref,
        (*srcs, add),
        r(tokens, 3, HIDDEN, dtype=bf16),
        True,
    )
    yield (
        "O3 attn_res.message x4",
        lambda *a: torch.stack(block_attention_residual_multi_strict(a[:4], a[4], qs), dim=1),
        lambda *a: torch.stack([block_attention_residual(a[:4], a[4], q) for q in qs], dim=1),
        tuple(srcs),
        r(tokens, 4, HIDDEN),
        True,
    )
    yield (
        "O3 message_gate + rmsnorm",
        lambda d, m, a, b, c: blend_cross_pass_message_rmsnorm_strict(
            d, m, GateWeights(a, b, c), nws[0]
        ),
        lambda d, m, a, b, c: tree_norm(
            blend_cross_pass_message_strict(d, m, GateWeights(a, b, c)), nws[0]
        ),
        (dest, msg, down, gain, forget),
        r(tokens, HIDDEN, dtype=bf16),
        True,
    )
    xn = r(tokens, HIDDEN, dtype=bf16, scale=3.0)
    yield (
        "O3 rmsnorm_tree",
        lambda x: inkling_rmsnorm_tree_strict(x, nws[1]),
        lambda x: tree_norm(x, nws[1]),
        (xn,),
        r(tokens, HIDDEN, dtype=bf16),
        True,
    )


def _float_leaves(inputs):
    leaves = []
    for t in inputs:
        leaf = t.detach().clone()
        if leaf.is_floating_point():
            leaf.requires_grad_(True)
        leaves.append(leaf)
    return leaves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows_out = []
    prefix_out: dict[str, torch.Tensor] = {}
    for tokens in TOKENS:
        for name, strict, ref, inputs, grad, bitwise_expected in _cases(tokens):
            leaves = _float_leaves(inputs)
            out = strict(*leaves)
            grads = torch.autograd.grad(out, [x for x in leaves if x.requires_grad], grad)
            with torch.no_grad():
                expected = ref(*inputs)
            row = {
                "op": name,
                "tokens": tokens,
                "fwd_sha256": _sha(out),
                "grad_sha256": [_sha(g) for g in grads],
                "bitwise_expected": bitwise_expected,
                "fwd_equals_reference": bool(torch.equal(out.detach(), expected)),
                "fwd_max_abs_diff_vs_reference": float(
                    (out.detach().float() - expected.float()).abs().max()
                ),
            }
            if tokens == PREFIX:
                prefix_out[name] = out.detach()[:PREFIX].clone()
            rows_out.append(row)
            print(json.dumps(row), flush=True)
    # Row invariance: the 4096-token inputs are drawn independently, so rerun
    # the 333-token inputs padded with extra rows and compare the prefix.
    invariance = {}
    for name, strict, _ref, inputs, _grad, _bw in _cases(PREFIX):
        if name in ("INK-28 merge_expert_rows",):
            continue  # the mapping is a permutation of exactly T*8 rows; covered by tests
        grown = []
        for t in inputs:
            if t.ndim >= 1 and t.shape[0] == PREFIX:
                extra = torch.randn(
                    (4096 - PREFIX, *t.shape[1:]), generator=torch.Generator().manual_seed(7)
                )
                grown.append(torch.cat([t, extra.to(t.dtype).cuda()]))
            else:
                grown.append(t)
        if name.startswith("INK-07/12"):
            # positions are bound in the closure for PREFIX tokens; skip, covered by tests
            continue
        with torch.no_grad():
            big = strict(*grown)
        invariance[name] = bool(torch.equal(big[:PREFIX], prefix_out[name]))
    meta = {
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
    }
    try:
        import triton

        meta["triton"] = triton.__version__
    except ImportError:
        pass
    with open(args.out, "w") as f:
        json.dump(
            {"meta": meta, "rows": rows_out, "row_invariance_333_in_4096": invariance}, f, indent=1
        )
    bad = [r for r in rows_out if r["bitwise_expected"] and not r["fwd_equals_reference"]]
    print(f"bitwise_expected rows not equal to reference: {len(bad)}")
    print(f"row invariance: {sum(invariance.values())}/{len(invariance)} true")


if __name__ == "__main__":
    main()
