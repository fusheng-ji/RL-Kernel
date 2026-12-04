# SPDX-License-Identifier: Apache-2.0
"""Strict attention contract and the PyTorch reference backend (INK-56 P1).

Contract (what every backend, including the batch-invariant Triton kernel of
the attention session, must implement)::

    out, lse = backend(q, k_store, v_store, rel, query_pos, query_seg,
                       block_table, block_size, window=..., scale=...)

* ``q`` [N, H, D] BF16: post-clip (and, for full layers, tau-scaled) queries
  of the new tokens, packed over segments (documents / requests).
* ``k_store`` / ``v_store`` [M, Hkv, D] BF16: key/value rows. The key at
  document position ``j`` of segment ``s`` is row
  ``block_table[s, j // block_size] * block_size + j % block_size``.
  Training passes the fresh K/V with ``block_size = 1``; inference passes a
  paged pool (``block_size = 128``) after writing the new rows.
* ``rel`` [N, H, E] BF16 relative logits; ``rel[i, h, d]`` is added to the
  score of the key at distance ``d = query_pos - key_pos`` when ``d < E``.
* Keys of query ``i``: same segment, positions ``max(0, p - window) .. p``
  (``window=None``: all ``0 .. p``). GQA head map ``h -> h // (H / Hkv)``.
* Returns ``out`` [N, H, D] BF16 (the softmax-weighted values, one cast) and
  ``lse`` [N, H] FP32 natural-log sum of exp over real keys (no sink).

Batch invariance: results for a query must depend only on its own document
prefix. The reference fixes the reduction graph by document position: keys
live in 64-wide tiles aligned to document position ``64 * t``; the score dot
uses a fixed pair tree over D; the max is exact; tile sums use the fixed pair
tree over the 64 slots (masked slots contribute exact zeros) and tiles are
left-folded in increasing position. Leading or trailing all-masked tiles add
exact zeros, so query chunking, packing and paging do not change any bit.
"""

from __future__ import annotations

from typing import Callable, Protocol

import torch

from rl_engine.ops.norm.fixed_tree import fixed_sum_last

TILE = 64
REFERENCE_KERNEL_ID = "rl_engine.inkling2.strict_attention.reference[tile64,pair-tree,fp32]"


class AttentionBackend(Protocol):
    kernel_id: str

    def __call__(
        self,
        q: torch.Tensor,
        k_store: torch.Tensor,
        v_store: torch.Tensor,
        rel: torch.Tensor,
        query_pos: torch.Tensor,
        query_seg: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        *,
        window: int | None,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def _tile_fold(tiles: torch.Tensor) -> torch.Tensor:
    """Left fold over the tile axis (dim 2 of [C, H, T, ...])."""
    acc = tiles[:, :, 0]
    for t in range(1, tiles.shape[2]):
        acc = acc + tiles[:, :, t]
    return acc


def reference_attention(
    q: torch.Tensor,
    k_store: torch.Tensor,
    v_store: torch.Tensor,
    rel: torch.Tensor,
    query_pos: torch.Tensor,
    query_seg: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    *,
    window: int | None,
    scale: float,
    budget_bytes: int = 1 << 30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager PyTorch implementation of the strict attention contract (slow)."""
    n, heads, dim = q.shape
    kv_heads = k_store.shape[1]
    extent = rel.shape[-1]
    if heads % kv_heads or k_store.shape[2] != dim or v_store.shape != k_store.shape:
        raise ValueError("invalid strict attention geometry")
    device = q.device
    head_map = torch.arange(heads, device=device) // (heads // kv_heads)
    pos = query_pos.long()
    outs, lses = [], []
    start = 0
    while start < n:
        # Chunk size only bounds memory; results do not depend on it.
        span = int(pos[start:].max()) + 1 if window is None else window + 1 + TILE
        per_query = 6 * heads * (span + 2 * TILE) * dim * 4
        stop = min(n, start + max(1, budget_bytes // per_query))
        qp = pos[start:stop]
        lo = torch.zeros_like(qp) if window is None else (qp - window).clamp(min=0)
        t_lo = int((lo // TILE).min())
        t_hi = int((qp // TILE).max()) + 1
        kpos = torch.arange(t_lo * TILE, t_hi * TILE, device=device)
        valid = (kpos[None, :] >= lo[:, None]) & (kpos[None, :] <= qp[:, None])
        safe = torch.where(valid, kpos[None, :], torch.zeros_like(kpos[None, :]))
        seg = query_seg[start:stop].long()
        rows = block_table[seg[:, None], safe // block_size].long() * block_size + (
            safe % block_size
        )
        # [C, L, Hkv, D] -> [C, H, L, D]
        k = k_store[rows][:, :, head_map].transpose(1, 2).float()
        v = v_store[rows][:, :, head_map].transpose(1, 2).float()
        qc = q[start:stop].float().unsqueeze(2)
        scores = fixed_sum_last(qc * k).squeeze(-1) * scale  # [C, H, L]
        distance = qp[:, None] - kpos[None, :]
        has_bias = (distance >= 0) & (distance < extent)
        index = distance.clamp(0, extent - 1)[:, None, :].expand(-1, heads, -1)
        bias = rel[start:stop].float().gather(-1, index)
        scores = torch.where(has_bias[:, None, :], scores + bias, scores)
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        peak = scores.amax(-1, keepdim=True)
        expo = (scores - peak).exp()  # masked -> exact 0
        c, ntiles = expo.shape[0], t_hi - t_lo
        denom = _tile_fold(fixed_sum_last(expo.view(c, heads, ntiles, TILE)))  # [C, H, 1]
        weighted = (expo.unsqueeze(-1) * v).view(c, heads, ntiles, TILE, dim)
        numer = _tile_fold(fixed_sum_last(weighted.transpose(-1, -2)).squeeze(-1))  # [C,H,D]
        outs.append((numer / denom).to(q.dtype))
        lses.append((peak + denom.log()).squeeze(-1))
        start = stop
    return torch.cat(outs), torch.cat(lses)


reference_attention.kernel_id = REFERENCE_KERNEL_ID  # type: ignore[attr-defined]

_BACKENDS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor]]] = {
    "reference": reference_attention,
}


def register_attention_backend(name: str, backend: Callable[..., tuple]) -> None:
    """Register a backend implementing the contract above (needs a ``kernel_id``)."""
    if not getattr(backend, "kernel_id", None):
        raise ValueError("attention backend must expose a kernel_id")
    _BACKENDS[name] = backend


def get_attention_backend(name: str) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    try:
        return _BACKENDS[name]
    except KeyError:
        raise KeyError(f"unknown strict attention backend {name!r}: {sorted(_BACKENDS)}") from None
