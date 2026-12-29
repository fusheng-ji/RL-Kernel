# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-scaled FP8 linear for diffusion transformers: the PyTorch reference.

``y = Qa(x) @ Qw(W)^T`` with E4M3 operands and power-of-two (UE8M0) scales:

* activation ``x [M, K]``: one scale per token and 128 channels
  (:func:`~rl_engine.kernels.ops.pytorch.quant.fp8_group_quant.fp8_group_quant`);
* weight ``W [N, K]``: one scale per 128 x 128 block (:func:`quantize_weight_blocks`).

No scale looks at another token, so a token's output cannot depend on its batch. The
usual per-tensor scheme breaks this property.

Fixed reduction order of the reference: FP32, channels ascending inside each group of 128,
then ``(partial * (s_x * s_w))`` over groups ascending. An E4M3 product is exact in FP32
and so is the multiplication by a power of two, so additions are the only rounding.

``scales=`` replays recorded activation scales: the FP8 bytes are then a function of ``x`` and
the record only. Values outside ``448 * scale`` saturate, and a NaN becomes ``-448 * scale``.

Backward, straight-through: ``dx = dy @ W_hat`` with ``W_hat = s_w * qw``, which is exact in
BF16. FP32 accumulation, N ascending. Scales count as constants. A value that saturates under
recorded scales still passes its gradient. The weight is frozen: there is no ``dW``.

These Python loops are the reference for tests; they are far too slow to train with.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.quant.fp8_group_quant import (
    EPS,
    FP8_MAX,
    GROUP_SIZE,
    SCALE_FLOOR,
    fp8_group_quant,
    ue8m0_ceil,
)

BLOCK = GROUP_SIZE


class Fp8Operand(NamedTuple):
    """``q`` E4M3 ``[M, K]`` and its FP32 power-of-two ``scales`` ``[M, K / 128]``."""

    q: Tensor
    scales: Tensor


def check_ue8m0_scales(scales: Tensor, shape: tuple[int, int], name: str = "scales") -> None:
    """Structure and value check of recorded scales (synchronises on CUDA)."""

    if scales.dtype != torch.float32 or tuple(scales.shape) != tuple(shape):
        raise ValueError(
            f"{name} must be FP32 {tuple(shape)}, got {scales.dtype} {tuple(scales.shape)}"
        )
    bits = scales.contiguous().view(torch.int32)
    exponent = bits >> 23  # a set sign bit makes this negative
    if bool(((bits & 0x7FFFFF) != 0).any() | (exponent < 1).any() | (exponent > 254).any()):
        raise ValueError(f"{name} must be positive finite powers of two (UE8M0)")


def quantize_weight_blocks(w: Tensor) -> tuple[Tensor, Tensor]:
    """``W [N, K]`` to E4M3 ``[N, K]`` and FP32 UE8M0 scales ``[N / 128, K / 128]``."""

    if w.ndim != 2 or 0 in w.shape or w.shape[0] % BLOCK or w.shape[1] % BLOCK:
        raise ValueError(f"weight shape {tuple(w.shape)} must be positive multiples of {BLOCK}")
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"weight must be floating point, got {w.dtype}")
    if not bool(torch.isfinite(w).all()):
        raise ValueError("weight holds non-finite values")
    n, k = w.shape
    blocks = w.detach().float().view(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    absmax = blocks.abs().amax(dim=(1, 3)).clamp_min(EPS)
    scale = ue8m0_ceil((absmax / torch.full_like(absmax, FP8_MAX)).clamp_min(SCALE_FLOOR))
    q = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(n, k)
    return q, scale.contiguous()


def dequantize_weight_blocks(q: Tensor, scale: Tensor) -> Tensor:
    """``W_hat`` in BF16, exact: an E4M3 value times a power of two is a BF16 value."""

    n, k = q.shape
    blocks = q.float().view(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    return (blocks * scale[:, None, :, None]).view(n, k).to(torch.bfloat16)


def apply_scales(x: Tensor, scales: Tensor) -> Tensor:
    """Quantize ``x [M, K]`` with given group scales ``[M, K / 128]``; NaN becomes -448."""

    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % BLOCK:
        raise ValueError(f"x must be [M, multiple of {BLOCK}], got {tuple(x.shape)}")
    rows, cols = x.shape
    if scales.dtype != torch.float32 or tuple(scales.shape) != (rows, cols // BLOCK):
        raise ValueError(
            f"scales must be FP32 {(rows, cols // BLOCK)}, got "
            f"{scales.dtype} {tuple(scales.shape)}"
        )
    value = x.float().view(rows, cols // BLOCK, BLOCK) / scales.unsqueeze(2)
    bound = value.new_tensor(FP8_MAX)
    value = torch.fmin(torch.fmax(value, -bound), bound)
    return value.to(torch.float8_e4m3fn).view(rows, cols)


def dequantize_activation(q: Tensor, scales: Tensor) -> Tensor:
    """``x_hat`` in BF16 (exact)."""

    rows, cols = q.shape
    groups = q.float().view(rows, cols // BLOCK, BLOCK)
    return (groups * scales.unsqueeze(2)).view(rows, cols).to(torch.bfloat16)


def fp8_block_gemm(qx: Tensor, sx: Tensor, qw: Tensor, sw: Tensor) -> Tensor:
    """``[M, K] x [N, K]^T`` in FP32 with the fixed order of the module docstring."""

    xf, wf = qx.float(), qw.float()
    acc = torch.zeros(xf.shape[0], wf.shape[0], device=xf.device)
    for group in range(xf.shape[1] // BLOCK):
        partial = torch.zeros_like(acc)
        for k in range(group * BLOCK, (group + 1) * BLOCK):
            partial = partial + xf[:, k, None] * wf[None, :, k]
        weight_scale = sw[:, group].repeat_interleave(BLOCK)
        acc = acc + partial * (sx[:, group, None] * weight_scale[None, :])
    return acc


def ordered_matmul_fp32(a: Tensor, b: Tensor) -> Tensor:
    """``a [M, R] @ b [R, N]`` in FP32, ``R`` ascending; product and sum round separately."""

    af, bf = a.float(), b.float()
    acc = torch.zeros(af.shape[0], bf.shape[1], device=af.device)
    for r in range(af.shape[1]):
        acc = acc + af[:, r, None] * bf[None, r, :]
    return acc


def add_bias(y: Tensor, bias: Tensor | None) -> Tensor:
    """FP32 ``y`` plus ``bias``, rounded once to BF16."""

    return (y if bias is None else y + bias.float()).to(torch.bfloat16)


class Fp8DitLinearOp:
    """The reference op of one weight ``(E4M3 [N, K], FP32 scales [N / 128, K / 128])``."""

    def __init__(self, weight: tuple[Tensor, Tensor], bias: Tensor | None = None) -> None:
        self.qw, self.sw = weight
        self.bias = bias
        blocks = (self.qw.shape[0] // BLOCK, self.qw.shape[1] // BLOCK)
        check_ue8m0_scales(self.sw, blocks, "weight scales")

    @classmethod
    def from_dense(cls, weight: Tensor, bias: Tensor | None = None) -> "Fp8DitLinearOp":
        return cls(quantize_weight_blocks(weight), bias)

    def quantize(self, x: Tensor, scales: Tensor | None = None) -> Fp8Operand:
        """With fresh group scales, or with the given ones (a replay)."""

        if scales is None:
            return Fp8Operand(*fp8_group_quant(x))
        return Fp8Operand(apply_scales(x, scales), scales)

    def gemm_fp32(self, operand: Fp8Operand) -> Tensor:
        """``[M, N]`` in FP32, before bias and rounding."""

        return fp8_block_gemm(*operand, self.qw, self.sw)

    def gemm(self, operand: Fp8Operand) -> Tensor:
        return add_bias(self.gemm_fp32(operand), self.bias)

    def forward(self, x: Tensor, scales: Tensor | None = None) -> Tensor:
        return self.gemm(self.quantize(x, scales))

    __call__ = forward

    def prepare_backward(self) -> None:
        """Every weight of this format has a backward."""

    def backward_dx(self, dy: Tensor) -> Tensor:
        """FP32 ``dy @ W_hat``."""

        return ordered_matmul_fp32(dy, dequantize_weight_blocks(self.qw, self.sw))


__all__ = [
    "BLOCK",
    "Fp8DitLinearOp",
    "Fp8Operand",
    "add_bias",
    "apply_scales",
    "check_ue8m0_scales",
    "dequantize_activation",
    "dequantize_weight_blocks",
    "fp8_block_gemm",
    "ordered_matmul_fp32",
    "quantize_weight_blocks",
]
