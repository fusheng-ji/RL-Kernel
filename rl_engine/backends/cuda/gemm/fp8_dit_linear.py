# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-scaled FP8 linear for diffusion transformers on CUDA.

Same operands as the reference :mod:`rl_engine.reference.gemm.fp8_dit_linear`. The quantizers are
byte-equal to it; the products differ from it in the order of their FP32 additions only.

The forward is DeepGEMM's ``fp8_gemm_nt`` with recipe ``(1, 128, 128)``. It has no split-K, fixes
its K block at 128 and walks K upwards whatever M and N are, so a row does not depend on its batch.

The backward is ``bf16_gemm_nt`` with FP32 output. On SM100 DeepGEMM passes that call on to
cuBLASLt (the profiler shows ``nvjet_sm100_*`` kernels), which picks its kernel by shape, so the
bits do depend on the number of rows. :meth:`Fp8DitLinear.backward_dx` therefore always launches it
with ``DGRAD_ROWS`` rows, zero-padded.
"""

from __future__ import annotations

from dataclasses import replace
from types import ModuleType

import torch
from torch import Tensor
from torch.nn.functional import pad

from rl_engine.kernels.ops.cuda.matmul import deepgemm
from rl_engine.kernels.ops.cuda.quant import (
    Fp8GroupQuantCudaOp,
    fp8_group_quant_cuda,
    fp8_group_quant_replay_cuda,
)
from rl_engine.reference.gemm.fp8_dit_linear import (
    BLOCK,
    Fp8Operand,
    add_bias,
    check_ue8m0_scales,
    dequantize_weight_blocks,
    quantize_weight_blocks,
)

DGRAD_ROWS = 1024

SM90 = replace(
    deepgemm.DSV4,
    user="DiT FP8 linear",
    arch=(9, 0),
    symbols=("fp8_gemm_nt", "bf16_gemm_nt", "get_num_sms"),
)
SM100 = replace(
    SM90,
    arch=(10, 0),
    version="2.8.0",
    module="vllm.third_party.deep_gemm",
    source="shipped in vLLM",
)


def resolve_backend(
    device: torch.device,
) -> tuple[ModuleType, deepgemm.DeepGemmCapability]:
    """DeepGEMM for this GPU; raises :class:`DeepGemmUnavailable` on any but SM90 and SM100."""

    sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 9
    return deepgemm.require_deepgemm(device, SM90 if sm90 else SM100)


class Fp8DitLinear:
    """``y = Qa(x) @ Qw(W)^T + bias`` with the interface of the reference op."""

    def __init__(self, weight: tuple[Tensor, Tensor], bias: Tensor | None = None) -> None:
        self.qw, self.sw = (t.contiguous() for t in weight)
        self.bias = bias
        if not self.qw.is_cuda or self.qw.dtype != torch.float8_e4m3fn or self.qw.ndim != 2:
            raise TypeError("weight must be a 2-D FP8 E4M3 CUDA tensor")
        if 0 in self.qw.shape or self.qw.shape[0] % BLOCK or self.qw.shape[1] % BLOCK:
            raise ValueError(f"weight shape {tuple(self.qw.shape)} must be multiples of {BLOCK}")
        self.out_features, self.in_features = self.qw.shape
        blocks = (self.out_features // BLOCK, self.in_features // BLOCK)
        check_ue8m0_scales(self.sw, blocks, "weight scales")
        self._dg, self.capability = resolve_backend(self.qw.device)
        Fp8GroupQuantCudaOp()  # fail closed without the quantizer
        # SM90 takes the power-of-two FP32 scales as they are, in DeepGEMM's TMA-aligned layout.
        # The SM100 build packs them itself and wants them contiguous. Neither rounds them.
        self._pass_fp32_scales = self.capability.device_capability[0] == 9

    @classmethod
    def from_dense(cls, weight: Tensor, bias: Tensor | None = None) -> "Fp8DitLinear":
        return cls(quantize_weight_blocks(weight), bias)

    def _check(self, t: Tensor, width: int, name: str) -> Tensor:
        if t.ndim != 2 or t.shape[1] != width:
            raise ValueError(f"{name} must be [M, {width}], got {tuple(t.shape)}")
        if t.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be BF16, got {t.dtype}")
        return t.contiguous()

    def quantize(self, x: Tensor, scales: Tensor | None = None) -> Fp8Operand:
        """With fresh group scales, or with the given ones (a replay)."""

        x = self._check(x, self.in_features, "x")
        if scales is None:
            return Fp8Operand(*fp8_group_quant_cuda(x))
        return Fp8Operand(fp8_group_quant_replay_cuda(x, scales), scales)

    def gemm_fp32(self, operand: Fp8Operand) -> Tensor:
        """``[M, N]`` in FP32, before bias and rounding."""

        q, scales = operand
        if q.ndim != 2 or q.shape[1] != self.in_features or q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"q must be FP8 [M, {self.in_features}]")
        if tuple(scales.shape) != (q.shape[0], self.in_features // BLOCK):
            raise ValueError(f"scales must be [M, {self.in_features // BLOCK}]")
        out = torch.empty(q.shape[0], self.out_features, device=q.device)
        if q.shape[0]:
            self._dg.fp8_gemm_nt(
                (q, scales if self._pass_fp32_scales else scales.contiguous()),
                (self.qw, self.sw),
                out,
                recipe=(1, BLOCK, BLOCK),
                disable_ue8m0_cast=self._pass_fp32_scales,
            )
        return out

    def gemm(self, operand: Fp8Operand) -> Tensor:
        return add_bias(self.gemm_fp32(operand), self.bias)

    def forward(self, x: Tensor, scales: Tensor | None = None) -> Tensor:
        return self.gemm(self.quantize(x, scales))

    __call__ = forward

    def prepare_backward(self) -> None:
        """Every weight of this format has a backward."""

    def backward_dx(self, dy: Tensor) -> Tensor:
        """FP32 ``dy @ W_hat``, batch-invariant."""

        dy = self._check(dy, self.out_features, "dy")
        out = torch.empty(dy.shape[0], self.in_features, device=dy.device)
        weight = dequantize_weight_blocks(self.qw, self.sw).t().contiguous()
        for start in range(0, dy.shape[0], DGRAD_ROWS):
            chunk = dy[start : start + DGRAD_ROWS]
            rows = chunk.shape[0]
            if rows == DGRAD_ROWS:
                self._dg.bf16_gemm_nt(chunk, weight, out[start : start + rows])
            else:
                full = out.new_empty(DGRAD_ROWS, self.in_features)
                self._dg.bf16_gemm_nt(pad(chunk, (0, 0, 0, DGRAD_ROWS - rows)), weight, full)
                out[start:] = full[:rows]
        return out


__all__ = ["DGRAD_ROWS", "Fp8DitLinear", "SM100", "SM90", "resolve_backend"]
