# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA block-scaled FP8 linear: the quantizers against the reference byte by byte, the products
under a forward error bound, and every row against itself in another batch."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.gemm import fp8_dit_linear as cuda
from rl_engine.kernels.ops.cuda.matmul.deepgemm import DeepGemmUnavailable
from rl_engine.reference.gemm.fp8_dit_linear import (
    BLOCK,
    Fp8DitLinearOp,
    apply_scales,
    dequantize_activation,
    dequantize_weight_blocks,
)
from rl_engine.validation.common import batch_invariance as bi
from tests.ops.gemm.fp8_dit_linear_cases import per_tensor_scales, randn, rowwise_case

# DiT shapes, scaled down: wide output, wide input, a feed-forward pair.
SHAPES = {
    "to_q": (3 * BLOCK, 2 * BLOCK),
    "to_out": (2 * BLOCK, 3 * BLOCK),
    "ff_up": (4 * BLOCK, 2 * BLOCK),
    "ff_down": (2 * BLOCK, 4 * BLOCK),
}


def _unavailable() -> str | None:
    try:
        cuda.resolve_backend(torch.device("cuda", 0))
    except DeepGemmUnavailable as exc:
        return str(exc)
    return None


REASON = _unavailable()
requires_backend = pytest.mark.skipif(REASON is not None, reason=str(REASON))


def _op(name: str, op_type=cuda.Fp8DitLinear):
    return op_type.from_dense(randn(*SHAPES[name], seed=0, device="cuda") * 0.05)


@requires_backend
def test_an_unsupported_gpu_is_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 6))
    cuda.deepgemm._require.cache_clear()
    with pytest.raises(DeepGemmUnavailable, match="SM86"):
        cuda.resolve_backend(torch.device("cuda", 0))


@requires_backend
@pytest.mark.parametrize("shape", [(BLOCK, BLOCK + 1), (BLOCK + 1, BLOCK)])
def test_a_shape_off_the_block_grid_is_refused(shape):
    with pytest.raises(ValueError, match="multiples of"):
        cuda.Fp8DitLinear.from_dense(torch.ones(*shape, device="cuda", dtype=torch.bfloat16))


@requires_backend
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_quantizers_emit_the_reference_bytes(name):
    op, golden = _op(name), _op(name, Fp8DitLinearOp)
    x = randn(37, SHAPES[name][1], seed=2, device="cuda")
    fresh = op.quantize(x)
    assert bi.bits_equal(fresh.q, golden.quantize(x).q)
    assert bi.bits_equal(op.quantize(x, fresh.scales).q, fresh.q)
    x[0, 0], x[1, 1], x[2, 2] = 1e4, -1e4, float("nan")
    quiet = op.quantize(randn(37, SHAPES[name][1], seed=3, device="cuda") * 1e-3).scales
    assert bi.bits_equal(op.quantize(x, quiet).q, apply_scales(x, quiet))


@requires_backend
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_products_sit_inside_the_forward_error_bound(name):
    n, k = SHAPES[name]
    op, golden = _op(name), _op(name, Fp8DitLinearOp)
    operand = op.quantize(randn(64, k, seed=4, device="cuda"))
    weight = dequantize_weight_blocks(op.qw, op.sw).double()
    exact = dequantize_activation(*operand).double() @ weight.t()
    # Both add the same exact products. K additions in FP32 drift by at most about K * 2^-24 of
    # the largest partial sum.
    bound = 4.0 * k * 2.0**-24 * float(exact.abs().max())
    for each in (op, golden):
        assert float((each.gemm_fp32(operand).double() - exact).abs().max()) < bound
    dy = randn(48, n, seed=6, device="cuda") * 0.1
    want = golden.backward_dx(dy)
    assert float((op.backward_dx(dy) - want).abs().max()) < 1e-4 * float(want.abs().max())


@requires_backend
@pytest.mark.parametrize("name", list(SHAPES))
def test_a_row_does_not_depend_on_its_batch(name):
    case = rowwise_case(_op(name), "cuda")
    for rows in (2, 6, 300, cuda.DGRAD_ROWS + 65):
        assert bi.differing_in_batch(case, rows) == [], rows
    assert bi.differing_after_chunk_reorder_pad(case, 300) == []
    assert bi.differing_after_restride(case, 300) == []
    assert bi.differing_between_runs(case, 512) == []


@requires_backend
def test_a_recorded_rollout_replays_bitwise_in_another_batch():
    op, row = _op("ff_up"), randn(1, SHAPES["ff_up"][1], seed=29, device="cuda")
    rollout = torch.cat([row, torch.full_like(row, 1e4)])
    scales = per_tensor_scales(rollout)
    recorded = op.quantize(rollout, scales)
    replayed = op.quantize(row, scales[:1].contiguous())
    assert bi.bits_equal(replayed.q, recorded.q[:1])
    assert bi.bits_equal(op.gemm(replayed), op.gemm(recorded)[:1])
    assert not bi.bits_equal(op.quantize(row, per_tensor_scales(row)).q, recorded.q[:1])
