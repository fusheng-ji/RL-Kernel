# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-scaled FP8 linear for diffusion transformers on CUDA (G7).

Same operands and reduction contract as the PyTorch golden
:mod:`rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear`; the quantizers are byte-equal
to it, the GEMMs agree with it up to the order of their FP32 additions.

========  ===========================================  =================================
GPU       forward                                      straight-through backward
========  ===========================================  =================================
SM100     DeepGEMM 2.8.0 (shipped in vLLM)             DeepGEMM BF16 GEMM, FP32 output
          ``fp8_gemm_nt``, recipe (1, 128, 128)
SM90      the pinned DSv4 DeepGEMM ``fp8_gemm_nt``     same, from the pinned module
other     raises :class:`DeepGemmUnavailable`          raises
========  ===========================================  =================================

Why these are batch-invariant. DeepGEMM's FP8 GEMM has no split-K, fixes its K block at
128 and walks K upwards whatever block M / N it picks from the shape. Its BF16 GEMM does
pick the K block from the shape and is *not* batch-invariant as it stands (measured on
SM100), so :meth:`Fp8DitLinear.backward_dx` always launches it with ``DGRAD_ROWS`` rows,
zero-padded. ``dW`` reduces over the tokens of the batch, so it is only claimed to be
run-to-run identical, never invariant to the batch.
"""

from __future__ import annotations

from types import ModuleType

import torch
from torch import Tensor

from rl_engine.kernels.ops.cuda.matmul.deepgemm import (
    DeepGemmCapability,
    DeepGemmUnavailable,
    require_deepgemm,
    require_deepgemm_sm100,
)
from rl_engine.kernels.ops.cuda.quant import (
    Fp8GroupQuantCudaOp,
    fp8_group_quant_cuda,
    fp8_group_quant_replay_cuda,
)
from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import (
    BLOCK,
    check_ue8m0_scales,
    dequantize_activation,
    dequantize_weight_blocks,
    quantize_weight_blocks,
)

DGRAD_ROWS = 1024


def resolve_backend(device: torch.device) -> tuple[str, ModuleType, DeepGemmCapability]:
    """``(name, deep_gemm module, capability)`` for this GPU; raises on any other."""

    if torch.version.hip is not None or not torch.cuda.is_available():
        raise DeepGemmUnavailable("the DiT FP8 linear requires NVIDIA CUDA")
    capability = torch.cuda.get_device_capability(device)
    if capability == (10, 0):
        return ("deepgemm_sm100", *require_deepgemm_sm100(device))
    if capability == (9, 0):
        module, info = require_deepgemm(device)
        if not hasattr(module, "bf16_gemm_nt"):
            raise DeepGemmUnavailable("deep_gemm lacks bf16_gemm_nt")
        return ("deepgemm_sm90", module, info)
    raise DeepGemmUnavailable(
        f"no DiT FP8 linear for SM{capability[0]}{capability[1]}; supported: SM90, SM100"
    )


class Fp8DitLinear:
    """Bias-free ``y = Qa(x) @ Qw(W)^T`` with the golden's interface."""

    def __init__(self, weight: tuple[Tensor, Tensor]) -> None:
        self.qw, self.sw = (t.contiguous() for t in weight)
        if not self.qw.is_cuda or self.qw.dtype != torch.float8_e4m3fn or self.qw.ndim != 2:
            raise TypeError("weight must be a 2-D FP8 E4M3 CUDA tensor")
        if 0 in self.qw.shape or self.qw.shape[0] % BLOCK or self.qw.shape[1] % BLOCK:
            raise ValueError(f"weight shape {tuple(self.qw.shape)} must be multiples of {BLOCK}")
        blocks = (self.qw.shape[0] // BLOCK, self.qw.shape[1] // BLOCK)
        check_ue8m0_scales(self.sw, blocks, "weight scales")
        self.name, self._dg, self.capability = resolve_backend(self.qw.device)
        Fp8GroupQuantCudaOp()  # fail closed without the quantizer
        # SM90 takes the UE8M0-valued FP32 scales as they are, in DeepGEMM's TMA-aligned
        # layout (as :class:`Fp8Linear` does); the SM100 build packs them itself and wants
        # them contiguous. Both paths were measured; neither rounds a power of two.
        self._pass_fp32_scales = self.name == "deepgemm_sm90"

    @classmethod
    def from_dense(cls, w: Tensor) -> "Fp8DitLinear":
        return cls(quantize_weight_blocks(w))

    @property
    def out_features(self) -> int:
        return self.qw.shape[0]

    @property
    def in_features(self) -> int:
        return self.qw.shape[1]

    def _check(self, t: Tensor, width: int, name: str) -> Tensor:
        if t.ndim != 2 or t.shape[1] != width:
            raise ValueError(f"{name} must be [M, {width}], got {tuple(t.shape)}")
        if t.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be BF16, got {t.dtype}")
        return t.contiguous()

    def quantize(self, x: Tensor, scales: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Fresh group scales, or the given ones (a replay)."""

        x = self._check(x, self.in_features, "x")
        if scales is None:
            return fp8_group_quant_cuda(x)
        return fp8_group_quant_replay_cuda(x, scales), scales

    def _gemm(self, q: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
        if q.ndim != 2 or q.shape[1] != self.in_features or q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"q must be FP8 [M, {self.in_features}]")
        if tuple(scales.shape) != (q.shape[0], self.in_features // BLOCK):
            raise ValueError(f"scales must be [M, {self.in_features // BLOCK}]")
        out = torch.empty(q.shape[0], self.out_features, device=q.device, dtype=dtype)
        if q.shape[0]:
            self._dg.fp8_gemm_nt(
                (q, scales if self._pass_fp32_scales else scales.contiguous()),
                (self.qw, self.sw),
                out,
                recipe=(1, BLOCK, BLOCK),
                disable_ue8m0_cast=self._pass_fp32_scales,
            )
        return out

    def forward_quantized(self, q: Tensor, scales: Tensor) -> Tensor:
        """``y [M, N]`` in BF16, rounded once."""

        return self._gemm(q, scales, torch.bfloat16)

    def forward_fp32(self, q: Tensor, scales: Tensor) -> Tensor:
        return self._gemm(q, scales, torch.float32)

    def forward(self, x: Tensor, scales: Tensor | None = None) -> Tensor:
        return self.forward_quantized(*self.quantize(x, scales))

    __call__ = forward

    def weight_bf16(self) -> Tensor:
        """``W_hat [N, K]`` in BF16: the dequantized weight the backward differentiates."""

        return dequantize_weight_blocks(self.qw, self.sw)

    def backward_dx(self, dy: Tensor) -> Tensor:
        """FP32 ``dy @ W_hat``, before the saturation mask (batch-invariant)."""

        dy = self._check(dy, self.out_features, "dy")
        out = torch.empty(dy.shape[0], self.in_features, device=dy.device)
        if not dy.shape[0]:
            return out
        wt = self.weight_bf16().t().contiguous()  # [K, N], the ``nt`` operand
        rows = DGRAD_ROWS
        buf = dy.new_zeros(rows, self.out_features)
        tail = out.new_empty(rows, self.in_features)
        for start in range(0, dy.shape[0], rows):
            take = min(rows, dy.shape[0] - start)
            if take == rows:
                self._dg.bf16_gemm_nt(dy[start : start + rows], wt, out[start : start + rows])
                continue
            buf[:take] = dy[start:]
            buf[take:] = 0
            self._dg.bf16_gemm_nt(buf, wt, tail)
            out[start:] = tail[:take]
        return out

    def backward_dw(self, dy: Tensor, q: Tensor, scales: Tensor) -> Tensor:
        """FP32 ``dy^T @ x_hat`` (run-to-run identical, not batch-invariant)."""

        dy = self._check(dy, self.out_features, "dy")
        if dy.shape[0] != q.shape[0]:
            raise ValueError(f"dy has {dy.shape[0]} rows, x has {q.shape[0]}")
        out = torch.zeros(self.out_features, self.in_features, device=dy.device)
        tokens = dy.shape[0]
        if not tokens:
            return out
        pad = -(-tokens // BLOCK) * BLOCK  # DeepGEMM wants K a multiple of the K block
        a = dy.new_zeros(self.out_features, pad)
        a[:, :tokens] = dy.t()
        b = dy.new_zeros(self.in_features, pad)
        b[:, :tokens] = dequantize_activation(q, scales).t()
        self._dg.bf16_gemm_nt(a, b, out)
        return out


def ordered_linear_fp32(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """``x @ weight^T + bias`` in FP32 for ``x [..., K]``: the projections that stay FP32.

    One ascending-K chain per element, byte-equal to the golden ``ordered_matmul_fp32``.
    """

    from rl_engine.kernels.ops.cuda.quant.fp8_group_quant import _extension

    ext = _extension()
    if not hasattr(ext, "ordered_gemm_fp32_forward"):
        raise RuntimeError("rl_engine._C lacks ordered_gemm_fp32_forward; rebuild it")
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    out = ext.ordered_gemm_fp32_forward(flat, weight.contiguous(), bias)
    return out.view(*x.shape[:-1], weight.shape[0])


__all__ = ["DGRAD_ROWS", "Fp8DitLinear", "ordered_linear_fp32", "resolve_backend"]
