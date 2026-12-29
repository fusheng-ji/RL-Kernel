# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reuse strict FA4 attention outputs when gradient checkpointing reruns a block.

A checkpointed block computes attention in the forward and again in the backward.
PyTorch's selective checkpointing can keep the first result, but only for operators
that go through its dispatcher. FA4 is a Python autograd function, so it stays
invisible. This module registers the same forward and backward as one operator and
adds the policy: which blocks keep their outputs, and how many bytes in total.
PyTorch owns the stored tensors and drops them with the autograd graph.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import weakref
from typing import Any, Callable, Container, Optional

import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from rl_engine.backends.cuda.attention.flash_attn import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
    _load_fa4_cute_op,
)

_BACKWARD_PARAMETERS = {"softmax_scale", "causal", "deterministic"}


@functools.lru_cache(maxsize=1)
def _load_fa4() -> tuple[Callable[..., Any], Callable[..., Any], str, str]:
    """Return FA4's forward, its backward, the package version and the API source."""
    forward, version, api_source = _load_fa4_cute_op()
    backward = getattr(importlib.import_module(api_source), "_flash_attn_bwd", None)
    if backward is None or _BACKWARD_PARAMETERS - set(inspect.signature(backward).parameters):
        raise StrictFlashAttentionUnavailable(f"{api_source} has no compatible _flash_attn_bwd")
    return forward, backward, version, api_source


@torch.library.custom_op("rl_kernel::strict_fa4_attention", mutates_args=())
def _strict_fa4_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: Optional[float],
    causal: bool,
    num_splits: int,
    pack_gqa: Optional[bool],
    deterministic: bool,
    verify: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _load_fa4()[0](
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        deterministic=deterministic,
        return_lse=True,
    )


_ATTENTION_OP = torch.ops.rl_kernel.strict_fa4_attention.default


def _save_for_backward(ctx, inputs, keyword_only_inputs, output) -> None:
    ctx.save_for_backward(*inputs[:3], *output)
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)
    ctx.controls = keyword_only_inputs


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def _backward(ctx, grad_out, _grad_lse):
    if torch.is_grad_enabled():
        raise RuntimeError("strict FA4 attention does not support create_graph=True")
    if grad_out is None:
        return None, None, None
    q, k, v, out, lse = ctx.saved_tensors
    controls = ctx.controls
    if controls["verify"]:
        again = _strict_fa4_attention(q, k, v, **controls)
        if not (_same_bits(out, again[0]) and _same_bits(lse, again[1])):
            raise RuntimeError(
                "kept attention outputs differ from a fresh forward on the recomputed Q/K/V"
            )
    return _load_fa4()[1](
        q,
        k,
        v,
        out,
        grad_out,
        lse,
        softmax_scale=controls["softmax_scale"],
        causal=controls["causal"],
        deterministic=controls["deterministic"],
    )


_strict_fa4_attention.register_autograd(_backward, setup_context=_save_for_backward)


def checkpointable_core(*, verify: bool = False) -> StrictFlashAttention4Core:
    """Build the strict FA4 core on the operator that selective checkpointing can see.

    The kernels and their arguments are unchanged. ``verify=True`` reruns every
    attention forward in the backward and raises unless all bits match. That undoes
    the speedup, so use it to check a new model or trainer, not to train.
    """

    def attention(
        q,
        k,
        v,
        *,
        softmax_scale=None,
        causal=False,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        return_lse=False,
    ):
        if not return_lse:
            raise ValueError("the checkpointable FA4 operator always returns the LSE")
        return _strict_fa4_attention(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            deterministic=deterministic,
            verify=verify,
        )

    _, _, version, api_source = _load_fa4()
    core = StrictFlashAttention4Core(_op=attention, _package_version=version)
    core.api_source = api_source
    return core


class _Region:
    """The decisions made for one checkpointed block call."""

    def __init__(self) -> None:
        self.kept_bytes = 0
        self.decisions: list[bool] = []
        self.replayed = 0


class AttentionOutputReuse:
    """Checkpoint blocks, but keep their attention outputs while they fit in ``max_bytes``.

    Pass :meth:`checkpoint` to Diffusers' ``enable_gradient_checkpointing``. Only
    attention built on :func:`checkpointable_core` is kept. ``blocks`` limits reuse
    to some blocks. Every other block, and every output over the limit, is
    recomputed as usual.
    """

    def __init__(self, *, max_bytes: int, blocks: Container[torch.nn.Module] | None = None) -> None:
        if max_bytes < 0:
            raise ValueError(f"max_bytes must not be negative; got {max_bytes}")
        self.max_bytes = max_bytes
        self.blocks = blocks
        self.live_bytes = 0
        self.peak_bytes = 0
        self.kept = 0
        self.recomputed = 0
        self._active = False

    def checkpoint(self, block: torch.nn.Module, *args: Any) -> Any:
        if self.blocks is not None and block not in self.blocks:
            return checkpoint(block, *args, use_reentrant=False)
        if self._active:
            raise RuntimeError("attention reuse does not support nested checkpoints")
        region = _Region()
        self._active = True
        try:
            output = checkpoint(
                block,
                *args,
                use_reentrant=False,
                context_fn=functools.partial(self._contexts, region),
            )
        finally:
            self._active = False
        if torch.is_grad_enabled() and not region.decisions:
            raise RuntimeError(
                f"{type(block).__name__} ran no attention built on checkpointable_core()"
            )
        return output

    def _contexts(self, region: _Region):
        contexts = create_selective_checkpoint_contexts(functools.partial(self._policy, region))
        # The autograd graph holds the recompute context, and the context holds the outputs.
        weakref.finalize(contexts[1], self._release, region)
        return contexts

    def _policy(self, region: _Region, ctx, op, *args, **kwargs) -> CheckpointPolicy:
        if op is not _ATTENTION_OP:
            return CheckpointPolicy.PREFER_RECOMPUTE
        if ctx.is_recompute:
            # Older PyTorch asks again in the backward. The answer must not change.
            keep = region.decisions[region.replayed % len(region.decisions)]
            region.replayed += 1
        else:
            q = args[0]
            size = q.numel() * q.element_size() + q.numel() // q.size(-1) * 4  # out + FP32 LSE
            keep = self.live_bytes + size <= self.max_bytes
            region.decisions.append(keep)
            if keep:
                region.kept_bytes += size
                self.live_bytes += size
                self.peak_bytes = max(self.peak_bytes, self.live_bytes)
                self.kept += 1
            else:
                self.recomputed += 1
        return CheckpointPolicy.MUST_SAVE if keep else CheckpointPolicy.MUST_RECOMPUTE

    def _release(self, region: _Region) -> None:
        self.live_bytes -= region.kept_bytes


__all__ = ["AttentionOutputReuse", "checkpointable_core"]
