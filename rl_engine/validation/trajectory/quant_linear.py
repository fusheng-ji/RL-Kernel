# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""A ``nn.Linear`` replacement that quantizes under recorded scales (N3, FP8 part).

:class:`QuantizedLinear` wraps either FP8 DiT linear — the PyTorch golden
(:class:`~rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear.Fp8DitLinearOp`) or the CUDA
one (:class:`~rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear.Fp8DitLinear`) — and asks a
:class:`~rl_engine.validation.trajectory.quant_record.QuantScaleStore` which scales to
use, so the same module serves a rollout (``"record"``), its recompute (``"replay"``) and
the unrecorded control (``"off"``).

The backward is the straight-through derivative of the fake-quantized linear map, as the
golden's module docstring states it: the gradient of ``x`` is masked where the activation
saturated its scale, which under fresh scales is nowhere and under a foreign record is
exactly where the record is wrong. Both gradients come from the op, so this file adds no
numerics of its own.

:func:`swap_linears` replaces the ``nn.Linear`` modules a predicate selects, in place, and
reports what it replaced and what it left alone; :func:`set_store` points the ones already
in a model at another store, which is how one process runs the rollout, the recompute and
the unrecorded control over the same weights — a quantized model is only honest about
its own coverage if the modules it skipped are named.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

import torch
from torch import Tensor, nn

from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import BLOCK, unsaturated_mask
from rl_engine.validation.trajectory.quant_record import QuantScaleStore


class Fp8LinearOp(Protocol):
    """What :class:`QuantizedLinear` needs of an FP8 DiT linear."""

    qw: Tensor
    sw: Tensor

    def quantize(self, x: Tensor, scales: Tensor | None = ...) -> tuple[Tensor, Tensor]: ...

    def forward_fp32(self, q: Tensor, scales: Tensor) -> Tensor: ...

    def backward_dx(self, dy: Tensor) -> Tensor: ...

    def backward_dw(self, dy: Tensor, q: Tensor, scales: Tensor) -> Tensor: ...


class _Fp8DitLinearFunction(torch.autograd.Function):
    """``y = Qa(x) @ Qw(W)^T (+ bias)`` with the straight-through backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        weight: Tensor | None,
        bias: Tensor | None,
        q: Tensor,
        used: Tensor,
        op: Fp8LinearOp,
        mask_saturation: bool,
    ) -> Tensor:
        acc = op.forward_fp32(q, used)
        if bias is not None:
            acc = acc + bias.float()
        ctx.op, ctx.mask_saturation = op, mask_saturation
        ctx.needs_bias_grad = bias is not None and bias.requires_grad
        ctx.save_for_backward(x if mask_saturation else x.new_empty(0), q, used)
        return acc.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        x, q, used = ctx.saved_tensors
        op: Fp8LinearOp = ctx.op
        dy = grad_out.contiguous().to(torch.bfloat16)
        dx: Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx = op.backward_dx(dy)
            if ctx.mask_saturation:
                dx = dx * unsaturated_mask(x, used)
            dx = dx.to(grad_out.dtype)
        dw = op.backward_dw(dy, q, used) if ctx.needs_input_grad[1] else None
        db = grad_out.float().sum(dim=0) if ctx.needs_bias_grad else None
        return dx, dw, db, None, None, None, None


class QuantizedLinear(nn.Module):
    """Drop-in for a bias-optional ``nn.Linear`` whose scales a store may supply.

    ``name`` is the key the store records under; it must be unique within a step.
    """

    def __init__(
        self,
        op: Fp8LinearOp,
        name: str,
        *,
        store: QuantScaleStore | None = None,
        bias: Tensor | None = None,
        weight: Tensor | None = None,
        mask_saturation: bool = True,
        scale_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.op, self.name, self.store = op, name, store
        self.mask_saturation = mask_saturation
        # ``scale_fn`` replaces the per-token-group recipe, for the negative controls:
        # ``per_tensor_scales`` makes a token's bytes depend on its batch.
        self.scale_fn = scale_fn
        self.in_features = int(op.qw.shape[1])
        self.out_features = int(op.qw.shape[0])
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        # The dense weight is kept only when a gradient for it is wanted; the forward
        # never reads it (the FP8 bytes in ``op`` are the weight).
        self.weight = None if weight is None else nn.Parameter(weight.detach().clone())
        self.calls = 0

    def extra_repr(self) -> str:
        return f"{self.in_features} -> {self.out_features}, name={self.name!r}"

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[1] != self.in_features:
            raise ValueError(f"{self.name}: expected {self.in_features} channels")
        xb = flat.to(torch.bfloat16)
        scales: Tensor | None = None if self.scale_fn is None else self.scale_fn(xb)
        if self.store is not None and self.store.mode == "replay":
            # The neighbours' fresh scales cost one extra quantization pass; only a
            # replay needs them, and only to leave them untouched beside the record.
            fresh = self.op.quantize(xb)[1] if scales is None else scales
            scales = self.store.resolve(self.name, fresh)
        q, used = self.op.quantize(xb, scales)
        if self.store is not None:
            self.store.observe(self.name, used, (self.op.qw, self.op.sw))
        out = _Fp8DitLinearFunction.apply(
            xb, self.weight, self.bias, q, used, self.op, self.mask_saturation
        )
        self.calls += 1
        return out.view(*x.shape[:-1], self.out_features).to(x.dtype)


def set_store(model: nn.Module, store: QuantScaleStore | None) -> int:
    """Point every :class:`QuantizedLinear` in ``model`` at ``store``; returns how many."""

    count = 0
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            module.store = store
            count += 1
    return count


@dataclass
class SwapReport:
    """What :func:`swap_linears` did, by name."""

    replaced: list[str]
    skipped: dict[str, str]

    def summary(self) -> dict[str, Any]:
        return {
            "replaced": sorted(self.replaced),
            "skipped": dict(sorted(self.skipped.items())),
            "replaced_count": len(self.replaced),
            "skipped_count": len(self.skipped),
        }


def swap_linears(
    model: nn.Module,
    select: Callable[[str, nn.Linear], bool],
    *,
    build: Callable[[Tensor], Fp8LinearOp],
    store: QuantScaleStore | None = None,
    mask_saturation: bool = True,
    scale_fn: Callable[[Tensor], Tensor] | None = None,
) -> SwapReport:
    """Replace the selected ``nn.Linear`` modules in ``model`` with quantized ones."""

    report = SwapReport(replaced=[], skipped={})
    targets: list[tuple[str, nn.Linear]] = [
        (name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear)
    ]
    for name, module in targets:
        if not select(name, module):
            report.skipped[name] = "not selected"
            continue
        shape = tuple(module.weight.shape)
        if shape[0] % BLOCK or shape[1] % BLOCK:
            report.skipped[name] = f"shape {shape} is not a multiple of {BLOCK}"
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        quantized = QuantizedLinear(
            build(module.weight.detach()),
            name,
            store=store,
            bias=module.bias.detach() if module.bias is not None else None,
            mask_saturation=mask_saturation,
            scale_fn=scale_fn,
        )
        quantized.to(module.weight.device)
        setattr(parent, leaf, quantized)
        report.replaced.append(name)
    return report


__all__ = ["Fp8LinearOp", "QuantizedLinear", "SwapReport", "set_store", "swap_linears"]
