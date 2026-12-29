# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference of the block-scaled FP8 linear, on the CPU.

Nothing is compared bitwise with ``torch.matmul``: its reduction order is private, and the
reference fixes its own.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.quant.fp8_group_quant import FP8_MAX, fp8_group_quant
from rl_engine.reference.gemm.fp8_dit_linear import (
    BLOCK,
    Fp8DitLinearOp,
    apply_scales,
    check_ue8m0_scales,
    dequantize_activation,
    dequantize_weight_blocks,
    fp8_block_gemm,
    ordered_matmul_fp32,
    quantize_weight_blocks,
)
from rl_engine.validation.common import batch_invariance as bi
from tests.ops.gemm.fp8_dit_linear_cases import per_tensor_scales, randn, rowwise_case

N, K = BLOCK, 2 * BLOCK


def _op(bias=None) -> Fp8DitLinearOp:
    return Fp8DitLinearOp.from_dense(randn(N, K, seed=0), bias)


# --- quantizers ---------------------------------------------------------------------------


def test_weight_blocks_get_independent_power_of_two_scales():
    w = randn(2 * BLOCK, 2 * BLOCK, seed=0)
    w[BLOCK:, BLOCK:] *= 1e4
    q, s = quantize_weight_blocks(w)
    check_ue8m0_scales(s, (2, 2), "weight scales")
    assert float(s[0, 0]) * 1e3 < float(s[1, 1])
    head_q, head_s = quantize_weight_blocks(w[:BLOCK, :BLOCK])
    assert bi.bits_equal(q[:BLOCK, :BLOCK], head_q) and torch.equal(s[:1, :1], head_s)


def test_dequantized_operands_are_exact_in_bf16():
    q, s = quantize_weight_blocks(randn(N, K, seed=0))
    exact = (q.float().view(1, BLOCK, 2, BLOCK) * s[:, None, :, None]).view(N, K)
    assert torch.equal(dequantize_weight_blocks(q, s).float(), exact)
    q, s = fp8_group_quant(randn(4, K, seed=1))
    exact = (q.float().view(4, 2, BLOCK) * s[..., None]).view(4, K)
    assert torch.equal(dequantize_activation(q, s).float(), exact)


def test_products_are_exact_and_only_the_additions_round():
    qw, sw = quantize_weight_blocks(randn(N, BLOCK, seed=0))
    scale = sw.double()[0].repeat_interleave(BLOCK)[None, :]
    single = torch.zeros(3, BLOCK, dtype=torch.bfloat16)
    single[:, 0] = randn(3, 1, seed=1)[:, 0]
    for x, tolerance in ((single, 0.0), (randn(3, BLOCK, seed=1), 1e-6)):
        qx, sx = fp8_group_quant(x)
        want = (qx.double() @ qw.double().t()) * sx.double() * scale
        got = fp8_block_gemm(qx, sx, qw, sw).double()
        torch.testing.assert_close(got, want, rtol=tolerance, atol=0)


@pytest.mark.parametrize("bad", ["dtype", "shape", 0.3, 0.0, -0.25])
def test_scales_that_are_not_positive_powers_of_two_are_refused(bad):
    s = torch.full((2, 2), 0.25)
    if bad == "dtype":
        s = s.to(torch.bfloat16)
    elif bad == "shape":
        s = s[:1]
    else:
        s[1, 1] = bad
    with pytest.raises(ValueError):
        check_ue8m0_scales(s, (2, 2))


def test_recorded_scales_saturate_and_pin_nan():
    x = torch.zeros(1, BLOCK, dtype=torch.bfloat16)
    x[0, :3] = torch.tensor([1e4, -1e4, float("nan")])
    q = apply_scales(x, torch.ones(1, 1)).float()
    assert q[0, :4].tolist() == [FP8_MAX, -FP8_MAX, -FP8_MAX, 0.0]


# --- rows and their batch -----------------------------------------------------------------


def test_a_row_does_not_depend_on_its_batch():
    case = rowwise_case(_op())
    assert bi.differing_in_batch(case, 9, distinct_rows=3) == []
    assert bi.differing_after_chunk_reorder_pad(case, 9) == []


def test_the_per_tensor_control_does():
    row = randn(1, K, seed=1)
    crowd = torch.cat([row, torch.full_like(row, 1e4)])
    alone = apply_scales(row, per_tensor_scales(row))
    assert not bi.bits_equal(apply_scales(crowd, per_tensor_scales(crowd))[:1], alone)


def test_recorded_scales_reproduce_a_row_of_any_batch():
    op, sample = _op(), randn(1, K, seed=14)
    rollout = torch.cat([sample, torch.full_like(sample, 1e4)])
    scales = per_tensor_scales(rollout)
    recorded = op.quantize(rollout, scales)
    replayed = op.quantize(sample, scales[:1])
    assert bi.bits_equal(replayed.q, recorded.q[:1])
    assert bi.bits_equal(op.gemm(replayed), op.gemm(recorded)[:1])
    assert not bi.bits_equal(op.quantize(sample, per_tensor_scales(sample)).q, recorded.q[:1])


def test_one_altered_scale_changes_that_row_only():
    op, x = _op(), randn(2, K, seed=15)
    q, scales = op.quantize(x)
    altered = scales.clone()
    altered[1, 1] *= 2.0
    bad = op.quantize(x, altered).q
    assert bi.bits_equal(bad[0], q[0]) and not bi.bits_equal(bad[1], q[1])


# --- output and gradient ------------------------------------------------------------------


def test_the_bias_is_added_in_fp32_before_the_one_rounding():
    bias = randn(N, 1, seed=2)[:, 0]
    x = randn(3, K, seed=17)
    fp32 = _op().gemm_fp32(_op().quantize(x))
    assert bi.bits_equal(_op(bias)(x), (fp32 + bias.float()).to(torch.bfloat16))
    assert bi.bits_equal(_op()(x), fp32.to(torch.bfloat16))


def test_dx_is_the_derivative_of_the_quantized_linear_map():
    op, dy = _op(), randn(3, N, seed=18)
    x_hat = dequantize_activation(*op.quantize(randn(3, K, seed=17))).float().requires_grad_()
    (x_hat @ dequantize_weight_blocks(op.qw, op.sw).float().t()).backward(dy.float())
    torch.testing.assert_close(op.backward_dx(dy), x_hat.grad, rtol=0, atol=1e-3)


def test_the_reduction_order_is_fixed():
    big = 2.0**24
    ones = torch.ones(3, 1)
    assert float(ordered_matmul_fp32(torch.tensor([[big, 1.0, -big]]), ones)) == 0.0
    assert float(ordered_matmul_fp32(torch.tensor([[big, -big, 1.0]]), ones)) == 1.0
