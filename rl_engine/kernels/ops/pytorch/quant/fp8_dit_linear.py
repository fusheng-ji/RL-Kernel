# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-scaled FP8 linear for diffusion transformers: FP32-accumulating golden (G7).

``y = Qa(x) @ Qw(W)^T`` with E4M3 operands and power-of-two (UE8M0) scales:

* activation ``x [M, K]``: one scale per token and 128 channels
  (:func:`~rl_engine.kernels.ops.pytorch.quant.fp8_group_quant.fp8_group_quant`);
* weight ``W [N, K]``: one scale per 128 x 128 block (:func:`quantize_weight_blocks`).

No scale looks at another token, so a token's output cannot depend on its batch. The
per-tensor scheme that breaks this property is kept as :func:`per_tensor_scales`, for the
negative controls.

Fixed reduction order of the golden: FP32, channels ascending inside each group of 128,
then ``(partial * (s_x * s_w))`` over groups ascending. An E4M3 product is exact in FP32
and so is the multiplication by a power of two, so additions are the only rounding.

``scales=`` replays recorded activation scales (N3): the FP8 bytes are then a function of
``x`` and the record only. Values outside ``448 * scale`` saturate.

Backward, straight-through. ``y`` is the linear map of the fake-quantized operands
``x_hat = s_x * qx`` and ``W_hat = s_w * qw``, both exact in BF16. Rounding is treated as
the identity and saturation as a constant, scales as constants::

    dx = (dy @ W_hat)    where |x| <= 448 * s_x, else 0      FP32 accumulation, N ascending
    dW = (dy^T @ x_hat)  where |W| <= 448 * s_w, else 0      FP32 accumulation, M ascending

Fresh scales never saturate a finite value, so both masks are all-true outside a replay
with foreign scales.

These Python loops are the reference for tests; they are far too slow to train with.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.quant.fp8_group_quant import (
    EPS,
    FP8_MAX,
    GROUP_SIZE,
    SCALE_FLOOR,
    fp8_group_quant,
    scale_layout,
    ue8m0_ceil,
)

BLOCK = GROUP_SIZE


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


def per_tensor_scales(x: Tensor) -> Tensor:
    """One scale for the whole batch, in the group layout. NOT batch-invariant.

    The common per-tensor FP8 recipe. It exists to show what the group scales avoid (a
    neighbour with a large value changes every token) and what recording repairs.
    """

    rows, cols = x.shape
    absmax = x.detach().abs().amax().float().clamp_min(EPS)
    scale = ue8m0_ceil((absmax / torch.full_like(absmax, FP8_MAX)).clamp_min(SCALE_FLOOR))
    out = scale_layout(rows, cols // BLOCK, x.device)
    return out.copy_(scale.expand(rows, cols // BLOCK))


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


def ordered_matmul_fp32(a: Tensor, b: Tensor, bias: Tensor | None = None) -> Tensor:
    """``a [M, R] @ b [R, N] + bias`` in FP32, one chain per element, ``R`` ascending.

    Starts from ``bias`` and rounds the product and the sum separately. Golden of
    ``csrc/cuda/gemm/ordered_gemm_fp32.cu``, the FP32 projections of a quantized DiT.
    """

    af, bf = a.float(), b.float()
    acc = torch.zeros(af.shape[0], bf.shape[1], device=af.device)
    if bias is not None:
        acc = acc + bias.float()
    for r in range(af.shape[1]):
        acc = acc + af[:, r, None] * bf[None, r, :]
    return acc


def unsaturated_mask(x: Tensor, scales: Tensor) -> Tensor:
    """Where the straight-through gradient of an activation passes."""

    return x.float().abs() <= FP8_MAX * scales.repeat_interleave(BLOCK, dim=1)


class Fp8DitLinearOp:
    """PyTorch golden. ``weight`` is ``(E4M3 [N, K], FP32 UE8M0 scales [N/128, K/128])``."""

    name = "fp8_dit_linear.golden"

    def __init__(self, weight: tuple[Tensor, Tensor]) -> None:
        self.qw, self.sw = weight
        blocks = (self.qw.shape[0] // BLOCK, self.qw.shape[1] // BLOCK)
        check_ue8m0_scales(self.sw, blocks, "weight scales")

    @classmethod
    def from_dense(cls, w: Tensor) -> "Fp8DitLinearOp":
        return cls(quantize_weight_blocks(w))

    def quantize(self, x: Tensor, scales: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Fresh group scales, or the given ones (a replay)."""

        return fp8_group_quant(x) if scales is None else (apply_scales(x, scales), scales)

    def forward_fp32(self, q: Tensor, scales: Tensor) -> Tensor:
        return fp8_block_gemm(q, scales, self.qw, self.sw)

    def forward_quantized(self, q: Tensor, scales: Tensor) -> Tensor:
        """``y [M, N]`` in BF16, rounded once."""

        return self.forward_fp32(q, scales).to(torch.bfloat16)

    def forward(self, x: Tensor, scales: Tensor | None = None) -> Tensor:
        return self.forward_quantized(*self.quantize(x, scales))

    __call__ = forward

    def backward_dx(self, dy: Tensor) -> Tensor:
        """FP32 ``dy @ W_hat``, before the saturation mask."""

        return ordered_matmul_fp32(dy, dequantize_weight_blocks(self.qw, self.sw))

    def backward_dw(self, dy: Tensor, q: Tensor, scales: Tensor) -> Tensor:
        """FP32 ``dy^T @ x_hat``."""

        return ordered_matmul_fp32(dy.t(), dequantize_activation(q, scales))


__all__ = [
    "BLOCK",
    "Fp8DitLinearOp",
    "apply_scales",
    "check_ue8m0_scales",
    "dequantize_activation",
    "dequantize_weight_blocks",
    "fp8_block_gemm",
    "ordered_matmul_fp32",
    "per_tensor_scales",
    "quantize_weight_blocks",
    "unsaturated_mask",
]
