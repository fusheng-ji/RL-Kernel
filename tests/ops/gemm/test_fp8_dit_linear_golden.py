# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch golden of the block-scaled FP8 DiT linear (G7), on the CPU.

Four properties, kept apart:

* the quantizers are exact where the format says they are (UE8M0 scales, BF16-exact
  fake-quantized operands, an FP8 product that FP32 adds without rounding);
* a token's output does not depend on the batch around it — asserted bitwise, with the
  per-tensor recipe as the negative control that must break;
* recorded scales reproduce the FP8 bytes of the run that recorded them, whatever the
  batch is at replay time (the N3 property), and a wrong record is visible;
* the straight-through backward is exactly the derivative of the fake-quantized linear
  map, including where saturation cuts the gradient off.

There is no bitwise comparison against ``torch.matmul`` anywhere: its reduction order is
private, and this golden deliberately fixes its own.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import (
    BLOCK,
    Fp8DitLinearOp,
    apply_scales,
    check_ue8m0_scales,
    dequantize_activation,
    dequantize_weight_blocks,
    fp8_block_gemm,
    ordered_matmul_fp32,
    per_tensor_scales,
    quantize_weight_blocks,
    unsaturated_mask,
)
from rl_engine.kernels.ops.pytorch.quant.fp8_group_quant import FP8_MAX, fp8_group_quant

K = 2 * BLOCK
N = BLOCK


def _weight(n: int = N, k: int = K, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=gen, dtype=torch.bfloat16)


def _rows(count: int, k: int = K, seed: int = 1) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(count, k, generator=gen, dtype=torch.bfloat16)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


class TestQuantizers:
    def test_weight_scales_are_ue8m0_and_shaped_by_blocks(self) -> None:
        q, s = quantize_weight_blocks(_weight(2 * BLOCK, 3 * BLOCK))
        assert q.dtype == torch.float8_e4m3fn and tuple(q.shape) == (2 * BLOCK, 3 * BLOCK)
        check_ue8m0_scales(s, (2, 3), "weight scales")
        assert torch.equal(s.log2(), s.log2().round())

    def test_weight_blocks_scale_independently(self) -> None:
        w = _weight(2 * BLOCK, 2 * BLOCK)
        w[BLOCK:, BLOCK:] *= 1e4
        q, s = quantize_weight_blocks(w)
        assert float(s[0, 0]) * 1e3 < float(s[1, 1])
        head = quantize_weight_blocks(w[:BLOCK, :BLOCK])
        assert torch.equal(_bytes(q[:BLOCK, :BLOCK]), _bytes(head[0]))
        assert torch.equal(s[:1, :1], head[1])

    def test_fake_quantized_operands_are_bf16_exact(self) -> None:
        q, s = quantize_weight_blocks(_weight())
        w_hat = dequantize_weight_blocks(q, s)
        exact = (q.float().view(1, BLOCK, 2, BLOCK) * s[:, None, :, None]).view(N, K)
        assert torch.equal(w_hat.float(), exact)
        qx, sx = fp8_group_quant(_rows(4))
        x_hat = dequantize_activation(qx, sx)
        assert torch.equal(x_hat.float(), (qx.float().view(4, 2, BLOCK) * sx[..., None]).view(4, K))

    def test_products_are_exact_and_only_the_additions_round(self) -> None:
        """One product per group is exact in FP32; a sum of 128 of them is not."""

        qw, sw = quantize_weight_blocks(_weight(N, BLOCK))
        single = torch.zeros(3, BLOCK, dtype=torch.bfloat16)
        single[:, 0] = _rows(3, BLOCK)[:, 0]
        qx, sx = fp8_group_quant(single)
        exact = (
            qx.double()[:, 0, None]
            * qw.double()[None, :, 0]
            * (sx.double()[:, 0, None] * sw.double()[0, 0])
        )
        assert torch.equal(fp8_block_gemm(qx, sx, qw, sw).double(), exact)

        qx, sx = fp8_group_quant(_rows(3, BLOCK))
        want = torch.zeros(3, N, dtype=torch.float64)
        for k in range(BLOCK):
            want = want + qx.double()[:, k, None] * qw.double()[None, :, k]
        want = want * (sx.double()[:, 0, None] * sw.double()[0].repeat_interleave(BLOCK)[None, :])
        torch.testing.assert_close(fp8_block_gemm(qx, sx, qw, sw).double(), want, rtol=1e-6, atol=0)

    @pytest.mark.parametrize("bad", ["dtype", "shape", "mantissa", "zero", "negative"])
    def test_check_ue8m0_scales_rejects(self, bad: str) -> None:
        s = torch.full((2, 2), 0.25)
        if bad == "dtype":
            s = s.to(torch.bfloat16)
        elif bad == "shape":
            s = s[:1]
        elif bad == "mantissa":
            s[1, 1] = 0.3
        elif bad == "zero":
            s[0, 1] = 0.0
        else:
            s[0, 0] = -0.25
        with pytest.raises(ValueError):
            check_ue8m0_scales(s, (2, 2))

    def test_apply_scales_saturates_instead_of_overflowing(self) -> None:
        x = torch.zeros(1, BLOCK, dtype=torch.bfloat16)
        x[0, 0] = 1e4
        x[0, 1] = -1e4
        x[0, 2] = float("nan")
        q = apply_scales(x, torch.ones(1, 1))
        assert float(q[0, 0].float()) == FP8_MAX
        assert float(q[0, 1].float()) == -FP8_MAX
        assert float(q[0, 2].float()) == -FP8_MAX  # NaN is pinned, never propagated


class TestBatchInvariance:
    """The same row, in different company, must give the same bytes."""

    @staticmethod
    def _layouts(row: torch.Tensor) -> list[tuple[str, torch.Tensor, int]]:
        extreme = torch.full_like(row, 1e4)
        return [
            ("alone", row[None], 0),
            ("pair", torch.cat([row[None], _rows(1, row.shape[0], seed=7)]), 0),
            ("position 3 of 4", torch.cat([_rows(3, row.shape[0], seed=8), row[None]]), 3),
            (
                "length 9",
                torch.cat(
                    [_rows(5, row.shape[0], seed=9), row[None], _rows(3, row.shape[0], seed=10)]
                ),
                5,
            ),
            ("beside 1e4", torch.cat([extreme[None], row[None], extreme[None]]), 1),
        ]

    def test_bytes_and_output_do_not_move(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        row = _rows(1)[0]
        ref_q, ref_s = op.quantize(row[None])
        ref_y = op.forward_fp32(ref_q, ref_s)
        for name, batch, index in self._layouts(row):
            q, s = op.quantize(batch)
            assert torch.equal(_bytes(q[index : index + 1]), _bytes(ref_q)), name
            assert torch.equal(s[index : index + 1], ref_s), name
            y = op.forward_fp32(q, s)
            assert torch.equal(y[index : index + 1], ref_y), name

    def test_per_tensor_control_breaks_under_a_large_neighbour(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        row = _rows(1)[0]
        ref_q, ref_s = op.quantize(row[None], per_tensor_scales(row[None]))
        moved = []
        for name, batch, index in self._layouts(row):
            scales = per_tensor_scales(batch)
            q, _ = op.quantize(batch, scales)
            if not torch.equal(_bytes(q[index : index + 1]), _bytes(ref_q)):
                moved.append(name)
            assert scales.shape[0] == batch.shape[0]
        assert "beside 1e4" in moved, "per-tensor scales must follow the batch amax"
        assert float(ref_s[0, 0]) > 0


class TestRecordedScales:
    """N3: a replay under a recorded record is a function of the row and the record."""

    def test_replay_reproduces_the_recorded_bytes_in_any_batch(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        rollout = torch.cat([_rows(2, seed=11), _rows(1, seed=12)])
        recorded_q, recorded_s = op.quantize(rollout)
        recorded_y = op.forward_fp32(recorded_q, recorded_s)
        sample = rollout[2:3]
        for extra in (0, 1, 5):
            batch = torch.cat([sample] + ([_rows(extra, seed=13)] if extra else []))
            scales = op.quantize(batch)[1].clone()  # neighbours keep their fresh scales
            scales[:1] = recorded_s[2:3]
            q, s = op.quantize(batch, scales)
            assert torch.equal(_bytes(q[:1]), _bytes(recorded_q[2:3]))
            assert torch.equal(op.forward_fp32(q, s)[:1], recorded_y[2:3])

    def test_per_tensor_rollout_needs_the_record_to_be_reproducible(self) -> None:
        """The negative control: without the record the same row re-quantizes differently."""

        op = Fp8DitLinearOp.from_dense(_weight())
        sample = _rows(1, seed=14)
        rollout = torch.cat([sample, torch.full_like(sample, 1e4)])
        recorded_s = per_tensor_scales(rollout)
        recorded_q, _ = op.quantize(rollout, recorded_s)
        replay_q, _ = op.quantize(sample, recorded_s[:1])
        assert torch.equal(_bytes(replay_q), _bytes(recorded_q[:1])), "with the record"
        fresh_q, _ = op.quantize(sample, per_tensor_scales(sample))
        assert not torch.equal(_bytes(fresh_q), _bytes(recorded_q[:1])), "without the record"

    def test_one_altered_scale_shows_up(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        x = _rows(2, seed=15)
        q, s = op.quantize(x)
        altered = s.clone()
        altered[1, 1] = float(altered[1, 1]) * 2.0
        bad_q, _ = op.quantize(x, altered)
        assert torch.equal(_bytes(bad_q[0]), _bytes(q[0]))
        assert not torch.equal(_bytes(bad_q[1]), _bytes(q[1]))

    def test_a_foreign_record_saturates_where_its_own_never_would(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        x = _rows(1, seed=16) * 100.0
        foreign = op.quantize(_rows(1, seed=16))[1]  # the record of the unscaled row
        assert not bool(unsaturated_mask(x, foreign).all())
        assert bool(unsaturated_mask(x, op.quantize(x)[1]).all())


class TestStraightThrough:
    def test_formulas_are_the_derivative_of_the_fake_quantized_linear_map(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        x = _rows(3, seed=17)
        q, s = op.quantize(x)
        dy = _rows(3, N, seed=18)
        x_hat = dequantize_activation(q, s).float().requires_grad_()
        w_hat = dequantize_weight_blocks(op.qw, op.sw).float().requires_grad_()
        (x_hat @ w_hat.t()).backward(dy.float())
        assert x_hat.grad is not None and w_hat.grad is not None
        torch.testing.assert_close(op.backward_dx(dy), x_hat.grad, rtol=0, atol=1e-3)
        torch.testing.assert_close(op.backward_dw(dy, q, s), w_hat.grad, rtol=0, atol=1e-3)

    def test_fresh_scales_never_mask(self) -> None:
        x = _rows(4, seed=19)
        x[0, 0] = 1e4
        q, s = fp8_group_quant(x)
        assert bool(unsaturated_mask(x, s).all())
        assert q.dtype == torch.float8_e4m3fn

    def test_the_mask_cuts_the_gradient_of_a_clipped_entry(self) -> None:
        op = Fp8DitLinearOp.from_dense(_weight())
        x = _rows(1, seed=20)
        x[0, 0] = 1e4
        _, s = op.quantize(_rows(1, seed=20))
        mask = unsaturated_mask(x, s)
        assert not bool(mask[0, 0]) and bool(mask[0, 1:].all())
        dx = op.backward_dx(_rows(1, N, seed=21)) * mask
        assert float(dx[0, 0]) == 0.0 and float(dx[0, 1:].abs().sum()) > 0.0


class TestOrderedMatmulFp32:
    def test_starts_from_the_bias_and_sums_ascending(self) -> None:
        a = torch.tensor([[1.0, 2.0, 4.0]])
        b = torch.tensor([[1.0], [0.5], [0.25]])
        bias = torch.tensor([8.0])
        assert float(ordered_matmul_fp32(a, b, bias)[0, 0]) == 11.0
        assert float(ordered_matmul_fp32(a, b)[0, 0]) == 3.0

    def test_catastrophic_cancellation_follows_the_fixed_order(self) -> None:
        big = 2.0**24
        a = torch.tensor([[big, 1.0, -big]])
        b = torch.ones(3, 1)
        assert float(ordered_matmul_fp32(a, b)[0, 0]) == 0.0  # (big + 1) rounds back to big
        order = torch.tensor([[big, -big, 1.0]])
        assert float(ordered_matmul_fp32(order, b)[0, 0]) == 1.0
