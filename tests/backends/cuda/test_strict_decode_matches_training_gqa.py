# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict paged decode vs the strict training forward, per GQA ratio (RFC #872 task 24).

The rollout decodes token t over the paged KV cache; training computes the same token
in one causal forward. Strict needs both rows bitwise equal. The small-query-tile decode
path fires only at GQA ratio 4 (Qwen3-8B at TP4). Qwen3-32B has ratio 8 (16/2 heads per
rank at TP4, 8/1 at TP8) and uses the library-default paged tile. Ratio 4 runs as the
control: it must pass, both with and without the small tile, or the setup does not
model the contract.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 9,
    reason="strict FA4 decode path is validated on SM90",
)

_PAGE = 16
# (Q heads, KV heads) per rank: 8B TP4 (control), 32B TP4, 32B TP8.
_HEADS = [(8, 2), (16, 2), (8, 1)]


def _core():
    pytest.importorskip("flash_attn.cute.interface")
    from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core

    return StrictFlashAttention4Core()


@pytest.mark.parametrize("train_path", ["bshd", "varlen"])
@pytest.mark.parametrize("small_tile", [True, False])
@pytest.mark.parametrize("length", [513, 2049, 4097])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("heads", _HEADS, ids=lambda h: f"q{h[0]}kv{h[1]}")
def test_paged_decode_row_matches_training_row(heads, batch, length, small_tile, train_path):
    q_heads, kv_heads = heads
    core = _core()
    if not small_tile:
        core._paged_decode_fwd = None
    torch.manual_seed(7 * length + q_heads + batch)
    q = torch.randn(batch, length, q_heads, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, length, kv_heads, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    scale = 128**-0.5

    if train_path == "bshd":
        positions = torch.arange(length, device="cuda").expand(batch, length)
        train = core.forward_bshd_with_lse(
            q,
            k,
            v,
            causal=True,
            scale=scale,
            query_position_ids=positions,
            key_position_ids=positions,
        )
        out_t = train.out[:, -1].contiguous()
        lse_t = train.lse[:, :, -1].contiguous()
    else:
        # The packed varlen launch of the round-1 strict training runtime
        # (StrictFlashAttention4Core.forward_varlen_with_lse in 9e06492bc), same kwargs.
        assert core._paged_op is not None
        cu = torch.arange(0, (batch + 1) * length, length, device="cuda", dtype=torch.int32)
        out_v, lse_v = core._paged_op(
            q.reshape(batch * length, q_heads, 128),
            k.reshape(batch * length, kv_heads, 128),
            v.reshape(batch * length, kv_heads, 128),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=length,
            max_seqlen_k=length,
            softmax_scale=scale,
            causal=True,
            num_splits=1,
            pack_gqa=q_heads > kv_heads,
            deterministic=True,
            return_lse=True,
        )
        last = cu[1:].long() - 1
        out_t = out_v[last].contiguous()
        lse_t = lse_v[:, last].transpose(0, 1).contiguous()

    pages = (length + _PAGE - 1) // _PAGE
    padded = pages * _PAGE

    def paged(x: torch.Tensor) -> torch.Tensor:
        full = torch.zeros(batch, padded, kv_heads, 128, device="cuda", dtype=x.dtype)
        full[:, :length] = x
        return full.reshape(batch * pages, _PAGE, kv_heads, 128)

    order = torch.randperm(batch * pages, device="cuda")
    k_cache = torch.empty_like(paged(k))
    v_cache = torch.empty_like(k_cache)
    k_cache[order] = paged(k)
    v_cache[order] = paged(v)
    page_table = order.to(torch.int32).reshape(batch, pages)
    decode = core.forward_paged_bshd_with_lse(
        q[:, -1:].contiguous(),
        k_cache,
        v_cache,
        page_table=page_table,
        seqused_k=torch.full((batch,), length, device="cuda", dtype=torch.int32),
        max_seqlen_k=padded,
        scale=scale,
    )
    used_small = decode.provenance["query_tile_m"] == 64
    assert used_small == (small_tile and q_heads == 4 * kv_heads)
    out_d, lse_d = decode.out[:, 0], decode.lse[:, :, 0]
    diff = (out_d.float() - out_t.float()).abs().max().item()
    lse_diff = (lse_d - lse_t).abs().max().item()
    bits = f"out max|diff| {diff:.3e}, lse max|diff| {lse_diff:.3e}"
    assert torch.equal(out_d.view(torch.int16), out_t.view(torch.int16)), bits
    assert torch.equal(lse_d, lse_t), bits
