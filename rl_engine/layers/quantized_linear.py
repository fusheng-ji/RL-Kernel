# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""An ``nn.Linear`` replacement for the 8-bit linears, with a straight-through backward.

The formats differ in their arithmetic only. That lives in an *op*, one per weight:
``rl_engine.backends.cuda.gemm.fp8_dit_linear`` and ``...int8_group_linear``, or their PyTorch
references. This module adds no arithmetic of its own.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

import torch
from torch import Tensor, nn


class QuantizedOp(Protocol):
    """The linear map of one quantized weight and its bias. ``operand`` is a tuple of tensors."""

    def quantize(self, x: Tensor) -> Any: ...

    def gemm(self, operand: Any) -> Tensor:
        """BF16 ``[M, N]``, rounded once, bias included."""

    def prepare_backward(self) -> None:
        """Raise now if :meth:`backward_dx` cannot run for this weight."""

    def backward_dx(self, dy: Tensor) -> Tensor: ...


class OperandSource(Protocol):
    """Quantizes instead of the op, for example with recorded scales."""

    def quantize(self, name: str, op: Any, x: Tensor) -> Any: ...


class _StraightThrough(torch.autograd.Function):
    """The gradient of the quantized linear map; quantizing itself counts as the identity."""

    @staticmethod
    def forward(ctx, x, weight, bias, op, operand):  # type: ignore[override]
        ctx.op = op
        if weight is not None and weight.requires_grad:
            ctx.save_for_backward(*operand)
        return op.gemm(operand)

    @staticmethod
    def backward(ctx, dy):  # type: ignore[override]
        need_x, need_w, need_b, _, _ = ctx.needs_input_grad
        dy = dy.contiguous()
        dx = ctx.op.backward_dx(dy).to(dy.dtype) if need_x else None
        dw = ctx.op.backward_dw(dy, ctx.saved_tensors) if need_w else None
        db = dy.float().sum(0) if need_b else None
        return dx, dw, db, None, None


class QuantizedLinear(nn.Module):
    """Runs ``linear`` through ``make_op(weight, bias)``.

    ``share_weight=True`` keeps the parameters of ``linear``. A frozen weight is quantized once,
    and again when an in-place update bumps the version counter of a parameter. Writes through
    ``.data`` do not bump it: call :meth:`refresh` after those. A trainable weight is quantized in
    every forward and needs an op with ``backward_dw``.

    ``share_weight=False`` keeps the quantized bytes only, which is what saves memory. The weight
    is then frozen for good.

    An FP32 input is rounded to BF16 first; the output has the dtype of the input.
    """

    def __init__(
        self,
        linear: nn.Linear,
        make_op: Callable[[Tensor, Tensor | None], Any],
        *,
        name: str = "",
        share_weight: bool = True,
        source: OperandSource | None = None,
    ) -> None:
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.name, self.source = name, source
        self._make_op = make_op
        self.weight = linear.weight if share_weight else None
        self.bias = linear.bias if share_weight else None
        self._key = self._state()
        self.op = self._quantized(linear.weight, linear.bias)

    def extra_repr(self) -> str:
        return f"{self.in_features} -> {self.out_features}, name={self.name!r}"

    def refresh(self) -> None:
        """Quantize the shared weight again before the next forward."""

        self._key = None

    def _state(self) -> tuple | None:
        shared = [p for p in (self.weight, self.bias) if p is not None]
        return tuple((p.data_ptr(), p._version, p.device) for p in shared)

    def _quantized(self, weight: Tensor, bias: Tensor | None) -> Any:
        return self._make_op(weight.detach(), None if bias is None else bias.detach())

    def _current(self) -> Any:
        if self.weight is None:
            return self.op
        trained = self.weight.requires_grad or (self.bias is not None and self.bias.requires_grad)
        state = self._state()
        if trained or state != self._key:
            self.op, self._key = self._quantized(self.weight, self.bias), state
        return self.op

    def forward(self, x: Tensor) -> Tensor:
        op = self._current()
        if torch.is_grad_enabled():
            if x.requires_grad:
                op.prepare_backward()
            if self.weight is not None and self.weight.requires_grad:
                if not hasattr(op, "backward_dw"):
                    raise TypeError(f"{type(op).__name__} cannot train its weight; freeze it")
        rows = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        with torch.no_grad():
            fixed = rows.detach()
            if self.source is None:
                operand = op.quantize(fixed)
            else:
                operand = self.source.quantize(self.name, op, fixed)
        y = _StraightThrough.apply(rows, self.weight, self.bias, op, operand)
        return y.view(*x.shape[:-1], y.shape[-1]).to(x.dtype)


def swap_linears(
    model: nn.Module, make: Callable[[str, nn.Linear], nn.Module | str]
) -> tuple[list[str], dict[str, str]]:
    """Replace the ``nn.Linear`` modules of ``model`` in place.

    ``make(name, linear)`` returns the new module, or the reason to keep the old one. Returns the
    names replaced, and the reason for each one kept: a report has to name what is not quantized.
    """

    replaced: list[str] = []
    kept: dict[str, str] = {}
    for name, linear in [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]:
        made = make(name, linear)
        if isinstance(made, str):
            kept[name] = made
            continue
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, made)
        replaced.append(name)
    return replaced, kept


def set_source(model: nn.Module, source: OperandSource | None) -> int:
    """Give every :class:`QuantizedLinear` of ``model`` this source; returns how many."""

    layers = [m for m in model.modules() if isinstance(m, QuantizedLinear)]
    for layer in layers:
        layer.source = source
    return len(layers)


__all__ = [
    "OperandSource",
    "QuantizedLinear",
    "QuantizedOp",
    "set_source",
    "swap_linears",
]
