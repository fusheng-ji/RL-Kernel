# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Grouped INT8 linear on B200: byte-equal to the PyTorch golden.

Wraps ``csrc/cuda/gemm/int8_group_linear_sm100.cu``; the numerics are defined by
``rl_engine.kernels.ops.pytorch.quant.int8_group_linear``. Fails closed when the
GPU is not SM100 or the extension was built without ``KERNEL_ALIGN_INT8_SM100=1``.
"""

from __future__ import annotations

import importlib
from functools import cached_property

import torch
from torch import Tensor, nn
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.quant.int8_group_linear import (
    Int8GroupOperand,
    Int8GroupWeight,
    check_group_channels,
    int8_group_linear_dw,
    int8_group_prepare_weight,
    shift_cap,
)

_SYMBOLS = ("int8_group_quantize", "int8_group_quantize_grad", "int8_group_gemm")


def _extension(device: torch.device):
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("int8_group_linear requires NVIDIA CUDA")
    if device.type != "cuda":
        raise RuntimeError(f"int8_group_linear requires a CUDA weight, got {device}")
    capability = torch.cuda.get_device_capability(device)
    if capability != (10, 0):
        raise RuntimeError(f"int8_group_linear supports SM100 (B200) only, got SM{capability}")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    missing = [name for name in _SYMBOLS if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(
            f"rl_engine._C lacks {missing}; rebuild with KERNEL_ALIGN_INT8_SM100=1 on a B200 host"
        )
    return ext


def _aligned(x: Tensor) -> Tensor:
    x = x.contiguous()
    return x.clone() if x.data_ptr() % 16 else x


def _pad256(v: Tensor) -> Tensor:
    return nn.functional.pad(v, (0, -v.numel() % 256))


class Int8GroupLinearCudaOp:
    """``y = x @ W^T + b`` for one weight, with the input and weight gradients."""

    def __init__(self, weight: Tensor, bias: Tensor | None = None) -> None:
        self._ext = _extension(weight.device)
        self.weight: Int8GroupWeight = int8_group_prepare_weight(weight, bias)
        self._scale = _pad256(self.weight.scale)
        self._bias = _pad256(self.weight.bias)

    def _operand(self, name: str, x: Tensor, channels: int) -> Tensor:
        if x.ndim != 2 or x.shape[1] != channels:
            raise ValueError(f"{name} must have shape [M, {channels}], got {tuple(x.shape)}.")
        if x.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be BF16, got {x.dtype}.")
        return _aligned(x)

    # Forward ---------------------------------------------------------------
    def quantize(self, x: Tensor) -> Int8GroupOperand:
        x = self._operand("x", x, self.weight.qw.shape[1])
        return Int8GroupOperand(*self._ext.int8_group_quantize(x, self.weight.cap))

    def gemm(self, operand: Int8GroupOperand) -> Tensor:
        return self._ext.int8_group_gemm(*operand, self.weight.qw, self._scale, self._bias)

    def forward(self, x: Tensor) -> Tensor:
        """``x`` BF16 ``[M, K]`` -> BF16 ``[M, N]``."""
        return self.gemm(self.quantize(x))

    __call__ = forward

    # Backward --------------------------------------------------------------
    @cached_property
    def _transposed(self) -> tuple[Tensor, int, Tensor, Tensor]:
        check_group_channels("out_features of a layer with a backward", self.weight.qw.shape[0])
        qwt = self.weight.qw.t().contiguous()
        one = torch.ones(qwt.shape[0], device=qwt.device)
        return qwt, shift_cap(qwt), one, torch.zeros_like(one)

    def quantize_grad(self, dy: Tensor) -> Int8GroupOperand:
        _, cap, _, _ = self._transposed
        dy = self._operand("dy", dy, self.weight.qw.shape[0])
        return Int8GroupOperand(*self._ext.int8_group_quantize_grad(dy, self._scale, cap))

    def backward_dx(self, dy: Tensor) -> Tensor:
        """``dy`` BF16 ``[M, N]`` -> BF16 ``[M, K]``."""
        qwt, _, one, zero = self._transposed
        return self._ext.int8_group_gemm(*self.quantize_grad(dy), qwt, one, zero)


class _Int8GroupLinearFn(torch.autograd.Function):
    """Straight-through: the gradient of the quantized linear map."""

    @staticmethod
    def forward(ctx, x, weight, bias, op):
        operand = op.quantize(x)
        ctx.op = op
        if weight.requires_grad:
            ctx.save_for_backward(*operand)
        return op.gemm(operand)

    @staticmethod
    def backward(ctx, dy):
        need_x, need_w, need_b, _ = ctx.needs_input_grad
        dx = ctx.op.backward_dx(dy) if need_x else None
        dw = int8_group_linear_dw(dy, Int8GroupOperand(*ctx.saved_tensors)) if need_w else None
        db = dy.float().sum(0) if need_b else None
        return dx, dw, db, None


class Int8GroupLinear(nn.Module):
    """Drop-in for ``nn.Linear`` on BF16 inputs, sharing its parameters.

    A frozen weight is quantized once. It is quantized again when an in-place
    update bumps the version counter of ``weight`` or ``bias``; writes through
    ``.data`` do not, so call :meth:`refresh` after loading weights that way. A
    trainable weight is quantized in every forward.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self._op: Int8GroupLinearCudaOp | None = None
        self._key: tuple | None = None
        self._current()

    def refresh(self) -> None:
        """Quantize the weight again before the next forward."""
        self._key = None

    def _current(self) -> Int8GroupLinearCudaOp:
        params = [p for p in (self.weight, self.bias) if p is not None]
        key = tuple((p.data_ptr(), p._version, p.device) for p in params)
        if self._op is None or self._key != key or any(p.requires_grad for p in params):
            self._op = Int8GroupLinearCudaOp(self.weight, self.bias)
            self._key = key
        return self._op

    def forward(self, x: Tensor) -> Tensor:
        op = self._current()
        needs_dx = torch.is_grad_enabled() and x.requires_grad
        if needs_dx:
            op._transposed  # reject an unsupported out_features before the backward
        flat = x.reshape(-1, x.shape[-1])
        y = _Int8GroupLinearFn.apply(flat, self.weight, self.bias, op)
        return y.view(*x.shape[:-1], y.shape[-1])
