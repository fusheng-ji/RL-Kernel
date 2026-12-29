# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Grouped INT8 linear: the PyTorch reference that defines the numerics.

``y = x @ W^T + b`` with INT8 operands whose sum of products is an exact INT32,
so the summation order cannot change a bit and one token's output depends on
that token only::

    weight      qw[n, k] = round(w / scale[n])         scale[n] = max|w[n]| / 127, FP32
    activation  q[m, k]  = round(x / 2^(base[m] + shift[m, c]))   c = k // 256
    sum         Y[m, n]  = sum_k (q[m, k] << shift[m, c]) * qw[n, k]              INT32
    output      BF16(FP32(FP32(FP32(Y) * scale[n]) * 2^base[m] + bias[n]))

Rounding is half to even everywhere. ``shift`` is in ``[0, 15]`` and at most
``cap``, a per-layer constant derived from the weight bytes such that ``Y``
cannot overflow; a group smaller than ``2^(max exponent - cap)`` loses low bits.

The backward is straight-through. ``dx = dy @ (scale * qw)`` is the same INT32
sum: ``FP32(dy * scale)`` is quantized by the activation rule and multiplied by
``qw^T``. ``dW = dy^T @ x_hat`` sums over tokens and is the BF16 matmul native
training uses, hence neither batch-invariant nor equal across devices.

A row holding a NaN or an infinity produces a row without finite values.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

GROUP_SIZE = 256
MAX_CHANNELS = 28672  # 112 groups
QMAX = 127
MAX_SHIFT = 15
NONFINITE_BASE = 128  # 2^128 has the FP32 bits of +inf
_ZERO_EXPONENT = -200  # group maximum below the smallest normal FP32


class Int8GroupWeight(NamedTuple):
    """A prepared weight. ``qw`` INT8 ``[N, K]``; ``scale`` and ``bias`` FP32 ``[N]``."""

    qw: Tensor
    scale: Tensor
    bias: Tensor
    cap: int


class Int8GroupOperand(NamedTuple):
    """``q`` INT8 ``[M, K]``, ``base`` INT32 ``[M]``, ``shift`` UINT8 ``[M, K / 256]``."""

    q: Tensor
    base: Tensor
    shift: Tensor


def _pow2(exponent: Tensor) -> Tensor:
    """FP32 ``2^exponent`` from the bit pattern, for exponents in ``[-126, 128]``."""
    return ((exponent.int() + 127) << 23).view(torch.float32)


def _grouped(x: Tensor) -> Tensor:
    return x.reshape(x.shape[0], x.shape[1] // GROUP_SIZE, GROUP_SIZE)


def _check_operand(name: str, x: Tensor, channels: int) -> None:
    if x.ndim != 2 or x.shape[1] != channels:
        raise ValueError(f"{name} must have shape [M, {channels}], got {tuple(x.shape)}.")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be BF16, got {x.dtype}.")


def check_group_channels(name: str, channels: int) -> None:
    """Raise unless ``channels`` can be the quantized (summed) dimension."""
    if channels <= 0 or channels % GROUP_SIZE or channels > MAX_CHANNELS:
        raise ValueError(
            f"{name} must be a multiple of {GROUP_SIZE} up to {MAX_CHANNELS}, got {channels}."
        )


def shift_cap(qw: Tensor) -> int:
    """Largest shift for which no row of ``qw`` can overflow the INT32 sum."""
    l1 = max(1, int(qw.long().abs().sum(1).max()))
    cap = min(MAX_SHIFT, ((2**31 - 1) // (QMAX * l1)).bit_length() - 1)
    if cap < 0:
        raise ValueError("the INT32 sum could overflow for this weight")
    return cap


def int8_group_prepare_weight(weight: Tensor, bias: Tensor | None = None) -> Int8GroupWeight:
    """Quantize ``weight [N, K]``; the bytes are the same on CPU and CUDA."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D, got shape {tuple(weight.shape)}.")
    check_group_channels("weight.shape[1]", weight.shape[1])
    if bias is not None and bias.shape != weight.shape[:1]:
        raise ValueError(f"bias must have shape {tuple(weight.shape[:1])}.")
    w = weight.detach().float()
    if not bool(torch.isfinite(w).all()):
        raise ValueError("weight must be finite")
    amax = w.abs().amax(1).clamp_min(2.0**-100)
    # Tensor divisor: CUDA turns tensor / python-scalar into a multiplication by
    # the rounded reciprocal, which differs from the CPU quotient.
    scale = amax / torch.full_like(amax, QMAX)
    qw = torch.round(w / scale[:, None]).clamp_(-QMAX, QMAX).to(torch.int8)
    b = torch.zeros_like(scale) if bias is None else bias.detach().float()
    return Int8GroupWeight(qw, scale, b, shift_cap(qw))


def _quantize(v: Tensor, cap: int) -> Int8GroupOperand:
    grouped = _grouped(v)
    bits = (grouped.contiguous().view(torch.int32) & 0x7FFFFFFF).amax(-1)
    # Smallest e with 127 * 2^e >= max|v|, read off the FP32 bits (127 = 1.984375 * 2^6).
    exponent = (bits >> 23) - 133 + ((bits & 0x7FFFFF) > 0x7E0000).int()
    exponent = torch.where(bits < 0x800000, _ZERO_EXPONENT, exponent)
    base = (exponent.amax(1) - cap).clamp(-126, 120)
    shift = (exponent - base[:, None]).clamp(0, MAX_SHIFT)
    q = torch.round(grouped * _pow2(-(base[:, None] + shift))[..., None])
    finite = (bits < 0x7F800000).all(1)
    q = torch.where(finite[:, None, None], q, 0.0).clamp_(-QMAX, QMAX)
    base = torch.where(finite, base, NONFINITE_BASE)
    return Int8GroupOperand(
        q.reshape(v.shape).to(torch.int8), base.to(torch.int32), shift.to(torch.uint8)
    )


def _gemm(a: Int8GroupOperand, qw: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
    shifted = _grouped(a.q).double() * (1 << a.shift.int())[..., None]
    # Every partial sum is an integer below 2^53, so FP64 is exact in any order.
    total = shifted.reshape(a.q.shape) @ qw.double().t()
    return ((total.float() * scale) * _pow2(a.base)[:, None] + bias).to(torch.bfloat16)


def int8_group_quantize(x: Tensor, weight: Int8GroupWeight) -> Int8GroupOperand:
    """Quantize the BF16 activation ``x [M, K]`` for ``weight``."""
    _check_operand("x", x, weight.qw.shape[1])
    return _quantize(x.float(), weight.cap)


def int8_group_gemm(operand: Int8GroupOperand, weight: Int8GroupWeight) -> Tensor:
    """INT32 sum, scales and bias: BF16 ``[M, N]``."""
    return _gemm(operand, weight.qw, weight.scale, weight.bias)


def int8_group_linear(x: Tensor, weight: Int8GroupWeight) -> Tensor:
    """``x [M, K]`` BF16 -> ``[M, N]`` BF16."""
    return int8_group_gemm(int8_group_quantize(x, weight), weight)


def int8_group_quantize_grad(dy: Tensor, weight: Int8GroupWeight) -> Int8GroupOperand:
    """Quantize ``FP32(dy * scale)`` for the product with ``qw^T``."""
    check_group_channels("weight.shape[0]", weight.qw.shape[0])
    _check_operand("dy", dy, weight.qw.shape[0])
    return _quantize(dy.float() * weight.scale, shift_cap(weight.qw.t()))


def int8_group_linear_dx(dy: Tensor, weight: Int8GroupWeight) -> Tensor:
    """Input gradient: ``dy [M, N]`` BF16 -> ``[M, K]`` BF16."""
    one = torch.ones(weight.qw.shape[1], device=dy.device)
    return _gemm(int8_group_quantize_grad(dy, weight), weight.qw.t(), one, torch.zeros_like(one))


def int8_group_linear_dw(dy: Tensor, operand: Int8GroupOperand) -> Tensor:
    """Weight gradient ``dy^T @ x_hat`` in BF16; sums over tokens, not batch-invariant."""
    q, base, shift = operand
    scale = _pow2((base[:, None] + shift.int()).clamp(max=NONFINITE_BASE))
    # Exact: an 8-bit integer times a power of two fits BF16.
    x_hat = (_grouped(q).float() * scale[..., None]).view(q.shape).to(torch.bfloat16)
    return dy.t() @ x_hat
