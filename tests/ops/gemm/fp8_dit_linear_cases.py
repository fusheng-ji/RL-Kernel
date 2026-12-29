# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Inputs shared by the tests of the block-scaled FP8 linear."""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.quant.fp8_group_quant import (
    EPS,
    FP8_MAX,
    SCALE_FLOOR,
    ue8m0_ceil,
)
from rl_engine.reference.gemm.fp8_dit_linear import BLOCK
from rl_engine.validation.common.batch_invariance import RowwiseCase


def randn(*shape: int, seed: int, device="cpu") -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.bfloat16).to(device)


def per_tensor_scales(x: Tensor) -> Tensor:
    """The usual per-tensor recipe, in the group layout: one scale for the whole batch.

    A neighbour with a large value moves every row. The control for what group scales avoid and
    recorded scales repair.
    """

    absmax = x.abs().amax().float().clamp_min(EPS)
    scale = ue8m0_ceil((absmax / torch.full_like(absmax, FP8_MAX)).clamp_min(SCALE_FLOOR))
    return scale.expand(x.shape[0], x.shape[1] // BLOCK).clone()


def rowwise_case(op, device="cpu") -> RowwiseCase:
    """Forward and input gradient of ``op``; every third row is a thousand times louder."""

    def make_rows(m: int, seed: int) -> list[Tensor]:
        loud = torch.where(torch.arange(m) % 3 == 1, 1e3, 1.0).to(torch.bfloat16)[:, None]
        x = randn(m, op.qw.shape[1], seed=seed) * loud
        dy = randn(m, op.qw.shape[0], seed=seed + 1000) * loud
        return [x.to(device), dy.to(device)]

    def run(rows: list[Tensor]) -> list[Tensor]:
        operand = op.quantize(rows[0])
        scales = operand.scales.contiguous()
        out = [operand.q, scales, op.gemm_fp32(operand), op.gemm(operand)]
        return [*out, op.backward_dx(rows[1])]

    return RowwiseCase("fp8 dit linear", ("q", "scales", "fp32", "output", "dx"), run, make_rows)
