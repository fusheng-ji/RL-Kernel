# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The grouped INT8 golden: operand rule, exact sum, rounding, and gradients."""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from rl_engine.kernels.ops.pytorch.quant.int8_group_linear import (
    GROUP_SIZE,
    int8_group_gemm,
    int8_group_linear,
    int8_group_linear_dw,
    int8_group_linear_dx,
    int8_group_prepare_weight,
    int8_group_quantize,
    int8_group_quantize_grad,
)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _case(rows=12, out=256, channels=512, seed=0):
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(out, channels, generator=gen).bfloat16()
    spread = torch.exp2(torch.randint(-12, 4, (rows, channels // GROUP_SIZE, 1), generator=gen))
    x = torch.randn(rows, channels // GROUP_SIZE, GROUP_SIZE, generator=gen) * spread
    return w, x.view(rows, channels).bfloat16(), torch.randn(out, generator=gen).bfloat16()


def _dequantize(operand):
    exponent = operand.base[:, None] + operand.shift.int()
    q = operand.q.double().view(operand.q.shape[0], -1, GROUP_SIZE)
    return (q * torch.exp2(exponent.double())[..., None]).view(operand.q.shape)


def test_group_exponent_is_the_smallest_that_covers_the_maximum():
    w = int8_group_prepare_weight(torch.ones(8, 256))
    peaks = [127.0, 128.0, 1.0, 0.9921875, 1.984375, 2.0, 3e38, 1.2e-38]
    x = torch.zeros(len(peaks), 256)
    x[:, 3] = torch.tensor(peaks)
    operand = int8_group_quantize(x.bfloat16(), w)
    exponent = (operand.base + operand.shift[:, 0].int()).tolist()
    for peak, e in zip(x.bfloat16()[:, 3].tolist(), exponent):
        assert Fraction(127) * Fraction(2) ** e >= Fraction(peak)
        if e > -126:
            assert Fraction(127) * Fraction(2) ** (e - 1) < Fraction(peak)


def test_quantization_rounds_half_to_even():
    w = int8_group_prepare_weight(torch.ones(8, 256))
    x = torch.zeros(1, 256)
    x[0, :6] = torch.tensor([127.0, 0.5, 1.5, 2.5, -0.5, -2.5])
    assert int8_group_quantize(x.bfloat16(), w).q[0, :6].tolist() == [127, 0, 2, 2, 0, -2]


def test_output_matches_exact_rational_arithmetic():
    w, x, bias = _case(rows=3, out=8, channels=512)
    weight = int8_group_prepare_weight(w, bias)
    operand = int8_group_quantize(x, weight)
    got = int8_group_gemm(operand, weight)
    for m in range(3):
        for n in range(8):
            total = 0
            for k in range(512):
                shift = int(operand.shift[m, k // GROUP_SIZE])
                total += (int(operand.q[m, k]) << shift) * int(weight.qw[n, k])
            assert abs(total) < 2**31
            y = torch.tensor(total, dtype=torch.int32).float() * weight.scale[n]
            y = y * 2.0 ** int(operand.base[m]) + weight.bias[n]
            assert torch.equal(_bits(y.bfloat16()[None]), _bits(got[m, n][None]))


def test_output_of_a_row_ignores_the_batch_around_it():
    w, x, bias = _case()
    weight = int8_group_prepare_weight(w, bias)
    want = _bits(int8_group_linear(x, weight))
    order = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(1))
    mixed = x[order].clone()
    mixed[1::2] *= 64
    assert torch.equal(_bits(int8_group_linear(mixed, weight))[::2], want[order][::2])
    for m in range(x.shape[0]):
        assert torch.equal(_bits(int8_group_linear(x[m : m + 1], weight))[0], want[m])


def test_largest_operands_do_not_overflow_the_int32_sum():
    # 112 groups of full-scale bytes with the full shift: the cap must shrink.
    weight = int8_group_prepare_weight(torch.ones(1, 28672))
    x = torch.ones(1, 28672).bfloat16()
    x[0, :256] = 2.0**-20
    operand = int8_group_quantize(x, weight)
    assert weight.cap == 2
    total = (operand.q.long().view(1, -1, 256) << operand.shift.long()[..., None]).sum() * 127
    assert int(total) < 2**31
    assert abs(int8_group_linear(x, weight).item() / (28672 - 256) - 1) < 1e-2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_rows_stay_nonfinite_and_do_not_leak(bad):
    w, x, bias = _case()
    weight = int8_group_prepare_weight(w, bias)
    want = _bits(int8_group_linear(x, weight))
    x[4, 300] = bad
    got = int8_group_linear(x, weight)
    assert not torch.isfinite(got[4]).any()
    keep = torch.arange(x.shape[0]) != 4
    assert torch.equal(_bits(got)[keep], want[keep])

    dy = torch.randn(3, 256).bfloat16()
    dy[1, 7] = bad
    dx = int8_group_linear_dx(dy, weight)
    assert not torch.isfinite(dx[1]).any()
    assert torch.isfinite(dx[[0, 2]]).all()


def test_dx_is_the_transposed_quantized_map():
    w, x, _ = _case(rows=6)
    weight = int8_group_prepare_weight(w)
    dy = torch.randn(6, 256, generator=torch.Generator().manual_seed(2)).bfloat16()
    grad = _dequantize(int8_group_quantize_grad(dy, weight))
    want = (grad @ weight.qw.double()).float() + 0.0
    assert torch.equal(_bits(int8_group_linear_dx(dy, weight)), _bits(want.bfloat16()))
    exact = dy.double() @ (weight.scale[:, None].double() * weight.qw.double())
    error = (int8_group_linear_dx(dy, weight).double() - exact).norm() / exact.norm()
    assert error < 0.02


def test_dw_uses_the_quantized_activation():
    w, x, _ = _case(rows=6)
    weight = int8_group_prepare_weight(w)
    operand = int8_group_quantize(x, weight)
    dy = torch.randn(6, 256, generator=torch.Generator().manual_seed(2)).bfloat16()
    want = dy.double().t() @ _dequantize(operand)
    got = int8_group_linear_dw(dy, operand)
    assert got.dtype == torch.bfloat16
    assert (got.double() - want).norm() / want.norm() < 4e-3


def test_empty_batch():
    weight = int8_group_prepare_weight(torch.ones(256, 256))
    empty = torch.empty(0, 256, dtype=torch.bfloat16)
    assert int8_group_linear(empty, weight).shape == (0, 256)
    assert int8_group_linear_dx(empty, weight).shape == (0, 256)


def test_unsupported_inputs_are_rejected():
    with pytest.raises(ValueError, match="multiple of 256"):
        int8_group_prepare_weight(torch.ones(8, 128))
    with pytest.raises(ValueError, match="multiple of 256"):
        int8_group_prepare_weight(torch.ones(1, 28672 + 256))
    with pytest.raises(ValueError, match="finite"):
        int8_group_prepare_weight(torch.full((1, 256), float("nan")))
    weight = int8_group_prepare_weight(torch.ones(8, 256))
    with pytest.raises(TypeError, match="BF16"):
        int8_group_linear(torch.ones(1, 256), weight)
    with pytest.raises(ValueError, match="multiple of 256"):
        int8_group_linear_dx(torch.ones(1, 8, dtype=torch.bfloat16), weight)
