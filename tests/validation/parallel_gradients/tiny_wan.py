# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""A tiny Wan-like video transformer with sequence parallelism, and the faults to plant in it.

Tokens are split over the ranks before the first block and gathered after the head ("ulysses",
"ring"), or split and gathered around every attention and feed-forward ("module"). Every fault keeps
shapes and collectives valid and is one that was reported for a public training stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

FAULTS = {
    # huggingface/diffusers 15510: the ring backward passes the K/V gradient to the wrong neighbour
    "ring_direction": "ring",
    # NVIDIA-NeMo/Megatron-Bridge 7384: the last gather sums the gradient of a replicated loss
    "gather_sums_loss": "ulysses",
    # huggingface/diffusers 15511: a gather between two layers drops the other ranks' part
    "gather_drops_parts": "module",
    # radixark/miles_diffusion 450: the gradient of a table lookup is summed row by row in BF16
    "bf16_lookup": "ulysses",
    # hao-ai-lab/FastVideo 2136: positions do not match the rank's tokens
    "rope_offset": "ulysses",
}


@dataclass(frozen=True)
class Layout:
    """How the model is split. ``group`` None is one process."""

    mode: str = "ulysses"  # "ulysses", "ring" or "module"
    fault: Optional[str] = None
    group: Optional[dist.ProcessGroup] = None

    @property
    def size(self) -> int:
        return dist.get_world_size(self.group) if self.group is not None else 1

    @property
    def rank(self) -> int:
        return dist.get_rank(self.group) if self.group is not None else 0


def _swap(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    """All-to-all of ``size`` equal parts along the first dimension."""

    if layout.size == 1:
        return x
    x = x.contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=layout.group)
    return out


def _gather(x: torch.Tensor, layout: Layout) -> list[torch.Tensor]:
    parts = [torch.empty_like(x) for _ in range(layout.size)]
    dist.all_gather(parts, x.contiguous(), group=layout.group)
    return parts


class HeadsForTokens(torch.autograd.Function):
    """(S/N, H, D) to (S, H/N, D), or back. The backward is the opposite exchange."""

    @staticmethod
    def forward(ctx, x, layout, back):
        ctx.layout, ctx.back = layout, back
        n = layout.size
        if back:
            tokens, heads, dim = x.shape
            parts = _swap(x.reshape(n, tokens // n, heads, dim), layout)
            return parts.permute(1, 0, 2, 3).reshape(tokens // n, heads * n, dim)
        tokens, heads, dim = x.shape
        parts = _swap(x.reshape(tokens, n, heads // n, dim).transpose(0, 1), layout)
        return parts.reshape(tokens * n, heads // n, dim)

    @staticmethod
    def backward(ctx, grad):
        return HeadsForTokens.apply(grad, ctx.layout, not ctx.back), None, None


class RingAttention(torch.autograd.Function):
    """Attention of the local queries to all keys. The backward passes each chunk's K/V gradient
    around the ring, as diffusers does."""

    @staticmethod
    def forward(ctx, q, k, v, layout):
        ctx.layout = layout
        keys, values = torch.cat(_gather(k, layout)), torch.cat(_gather(v, layout))
        ctx.save_for_backward(q, keys, values)
        return dense_attention(q, keys, values)

    @staticmethod
    def backward(ctx, grad):
        layout: Layout = ctx.layout
        n = layout.size
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_() for t in ctx.saved_tensors]
            dq, dk, dv = torch.autograd.grad(dense_attention(*leaves), leaves, grad)
        # Per chunk of keys: what this rank's queries add to it.
        chunks = torch.stack([dk, dv]).chunk(n, dim=1)
        # Rank r handles chunk r + i in step i, so the sum for a chunk must move to rank r - 1.
        hop = 1 if layout.fault == "ring_direction" else -1
        total = torch.zeros_like(chunks[0])
        for i in range(n):
            total = total + chunks[(layout.rank + i) % n]
            total = _gather(total, layout)[(layout.rank - hop) % n]
        return dq, total[0], total[1], None


class Gather(torch.autograd.Function):
    """All tokens on every rank. ``sums`` picks the backward: the local part of the gradient, right
    when every rank holds the whole one, or of its sum, right when each rank holds a part."""

    @staticmethod
    def forward(ctx, x, layout, sums):
        ctx.layout, ctx.sums = layout, sums
        return torch.cat(_gather(x, layout))

    @staticmethod
    def backward(ctx, grad):
        if ctx.sums:
            grad = grad.clone()
            dist.all_reduce(grad, group=ctx.layout.group)
        return grad.chunk(ctx.layout.size)[ctx.layout.rank], None, None


class RowByRowLookup(torch.autograd.Function):
    """``table[index]`` whose backward rounds to BF16 after every row. On CUDA ``table[index]``,
    ``index_select`` and ``gather`` do that; on the CPU ``table[index]`` and ``embedding`` do."""

    @staticmethod
    def forward(ctx, table, index):
        ctx.rows = table.shape[0]
        ctx.save_for_backward(index)
        return table[index]

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        out = grad.new_zeros((ctx.rows, *grad.shape[1:]))
        for row in range(ctx.rows):
            total = out[row]
            for term in grad[index == row]:
                total += term
        return out, None


def dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(0, 1)


def rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate each head by its (frame, height, width) position."""

    per_axis = x.shape[-1] // 6
    speed = 10.0 ** -(torch.arange(per_axis, dtype=torch.float32) / per_axis)
    angle = (positions[:, :, None] * speed).flatten(1)[:, None].to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, text_dim: int):
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_k = nn.RMSNorm(dim // heads), nn.RMSNorm(dim // heads)
        self.to_q, self.to_k = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.to_v, self.to_out = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.cross_q, self.cross_kv = nn.Linear(dim, dim), nn.Linear(text_dim, 2 * dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.randn(6, dim) / dim**0.5)

    def self_attention(self, x, positions, layout: Layout):
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)) for f in (self.to_q, self.to_k, self.to_v))
        q, k = rope(self.norm_q(q), positions), rope(self.norm_k(k), positions)
        if layout.size == 1:
            out = dense_attention(q, k, v)
        elif layout.mode == "ring":
            out = RingAttention.apply(q, k, v, layout)
        else:
            q, k, v = (HeadsForTokens.apply(t, layout, False) for t in (q, k, v))
            out = HeadsForTokens.apply(dense_attention(q, k, v), layout, True)
        return self.to_out(out.flatten(1))

    def cross_attention(self, x, text):
        q = self.cross_q(x).unflatten(-1, (self.heads, -1))
        k, v = self.cross_kv(text).unflatten(-1, (self.heads, -1)).chunk(2, dim=-1)
        return dense_attention(q, k, v).flatten(1)

    def forward(self, x, time, positions, text, layout: Layout):
        shift, scale, gate, shift2, scale2, gate2 = (time + self.modulation).unbind(1)
        whole = layout.mode == "module" and layout.size > 1

        def run(layer, tokens, *args):
            if not whole:
                return layer(tokens, *args)
            args = [a.chunk(layout.size)[layout.rank] if a is positions else a for a in args]
            out = layer(tokens.chunk(layout.size)[layout.rank], *args)
            return Gather.apply(out, layout, layout.fault != "gather_drops_parts")

        h = self.norm(x) * (1 + scale) + shift
        x = x + gate * run(self.self_attention, h, positions, layout)
        x = x + run(self.cross_attention, x, text)
        return x + gate2 * run(self.ffn, self.norm(x) * (1 + scale2) + shift2)


class TinyWan(nn.Module):
    """Two timesteps, the first frame's and the others', as in image-to-video."""

    def __init__(self, dim: int = 48, heads: int = 8, layers: int = 2, text_dim: int = 16):
        super().__init__()
        self.patch = nn.Linear(4, dim)
        self.time = nn.Sequential(nn.Linear(8, dim), nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.text = nn.Linear(text_dim, text_dim)
        self.blocks = nn.ModuleList(Block(dim, heads, text_dim) for _ in range(layers))
        self.head = nn.Linear(dim, 4)

    def forward(self, video, grid, text, layout: Layout = Layout()):
        """``video`` is (tokens, 4), ``grid`` the (frame, height, width) of every token."""

        x = self.patch(video)
        steps = torch.linspace(0, 1, 16, dtype=x.dtype).reshape(2, 8)
        table = self.time(steps).unflatten(1, (6, -1))
        index = (grid[:, 0] > 0).long()
        text = self.text(text)
        if layout.size > 1 and layout.mode != "module":
            x, index = (t.chunk(layout.size)[layout.rank] for t in (x, index))
            start = 0 if layout.fault == "rope_offset" else layout.rank
            grid = grid.chunk(layout.size)[start]
        if layout.fault == "bf16_lookup":
            time = RowByRowLookup.apply(table, index)
        else:
            time = table.index_select(0, index)
        for block in self.blocks:
            x = block(x, time, grid, text, layout)
        x = self.head(x)
        if layout.size > 1 and layout.mode != "module":
            x = Gather.apply(x, layout, layout.fault == "gather_sums_loss")
        return x


def build(dtype: torch.dtype = torch.float64) -> TinyWan:
    torch.manual_seed(0)
    return TinyWan().to(torch.float64).to(dtype)


def loss_of(model: TinyWan, layout: Layout = Layout(), tokens: int = 32) -> torch.Tensor:
    """One sample, the same on every rank, with a flow-matching loss."""

    frames, height = tokens // 16, 4
    grid = torch.cartesian_prod(torch.arange(frames), torch.arange(height), torch.arange(4)).float()
    generator = torch.Generator().manual_seed(1)
    dtype = model.head.weight.dtype
    video, target = (
        torch.randn(tokens, 4, generator=generator, dtype=torch.float64).to(dtype) for _ in range(2)
    )
    text = torch.randn(5, 16, generator=generator, dtype=torch.float64).to(dtype)
    out = model(video, grid, text, layout)
    return (out.to(torch.promote_types(dtype, torch.float32)) - target - 1).square().mean()


def reduce_like_the_loop(model: TinyWan, layout: Layout) -> None:
    """Combine the ranks' gradients in place, by the rule that fits the healthy layout."""

    for name, p in model.named_parameters():
        assert p.grad is not None
        dist.all_reduce(p.grad, group=layout.group)
        # With the summing gather, Megatron-Bridge averaged these, which hid the fault in them.
        hidden = layout.fault == "gather_sums_loss" and not name.startswith("blocks.")
        if layout.mode == "module" or hidden:
            p.grad /= layout.size


def reported_norm(model: TinyWan, layout: Layout, meshes: int = 1) -> float:
    """The total norm from each rank's shard of the gradients. hao-ai-lab/FastVideo 2183: equal
    device meshes counted as different ones, so the squares were summed over the ranks again."""

    flat = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])
    square = flat.tensor_split(layout.size)[layout.rank].double().square().sum()
    for _ in range(meshes):
        dist.all_reduce(square, group=layout.group)
    return square.sqrt().item()
