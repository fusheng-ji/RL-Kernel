# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA block-scaled FP8 DiT linear (G7), on the GPU it was built for.

Four properties, kept apart:

* **fail closed** — an unsupported architecture or an unpinned DeepGEMM raises instead of
  running something else; nothing falls back silently;
* **byte-exact where bytes are the contract** — the replay quantizer and the ordered FP32
  GEMM reproduce the golden's bytes, so a recorded rollout can be replayed across the two
  implementations;
* **batch invariance** — a token's output does not move when its neighbours, its position,
  the sequence length or a neighbour's magnitude change, asserted bitwise, with the
  per-tensor recipe as the negative control that must break;
* **accuracy against the golden** — the GEMM adds the same exact FP8 products in a
  different order, so it is compared under a forward-error bound, never bitwise, and both
  are compared against an FP64 evaluation of the same quantized operands.

Shapes are the DiT ones, scaled down: ``to_q`` (wide output), ``to_out`` (wide input) and
one feed-forward pair.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from rl_engine.kernels.ops.cuda.matmul import deepgemm as dgmod
from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import (
    BLOCK,
    Fp8DitLinearOp,
    apply_scales,
    dequantize_activation,
    dequantize_weight_blocks,
    ordered_matmul_fp32,
    per_tensor_scales,
)
from rl_engine.kernels.ops.pytorch.quant.fp8_group_quant import fp8_group_quant

fp8_dit_linear = pytest.importorskip(
    "rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear", reason="CUDA build not importable"
)
Fp8DitLinear = fp8_dit_linear.Fp8DitLinear
DGRAD_ROWS = fp8_dit_linear.DGRAD_ROWS


def _supported() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        fp8_dit_linear.resolve_backend(torch.device("cuda", 0))
    except Exception:
        return False
    return True


def _extension_has(symbol: str) -> bool:
    try:
        return hasattr(importlib.import_module("rl_engine._C"), symbol)
    except ImportError:
        return False


requires_backend = pytest.mark.skipif(
    not _supported(), reason="no supported DeepGEMM backend on this GPU"
)
requires_replay_kernel = pytest.mark.skipif(
    not _extension_has("fp8_group_quant_replay_forward"),
    reason="rl_engine._C lacks fp8_group_quant_replay_forward",
)
requires_ordered_gemm = pytest.mark.skipif(
    not _extension_has("ordered_gemm_fp32_forward"),
    reason="rl_engine._C lacks ordered_gemm_fp32_forward",
)

SHAPES = {
    "to_q": (3 * BLOCK, 2 * BLOCK),
    "to_out": (2 * BLOCK, 3 * BLOCK),
    "ff_up": (4 * BLOCK, 2 * BLOCK),
    "ff_down": (2 * BLOCK, 4 * BLOCK),
}


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


def _weight(shape: tuple[int, int], seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05


def _rows(count: int, width: int, seed: int = 1) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(count, width, generator=gen, device="cuda", dtype=torch.bfloat16)


class TestGate:
    @requires_backend
    def test_the_backend_names_itself_and_its_build(self) -> None:
        name, module, capability = fp8_dit_linear.resolve_backend(torch.device("cuda", 0))
        assert name in {"deepgemm_sm100", "deepgemm_sm90"}
        assert capability.device_capability == torch.cuda.get_device_capability(0)
        assert capability.nvcc and capability.num_sms > 0
        assert hasattr(module, "fp8_gemm_nt")
        expected = (10, 0) if name == "deepgemm_sm100" else (9, 0)
        assert capability.device_capability == expected

    @requires_backend
    def test_an_unknown_architecture_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 6))
        with pytest.raises(dgmod.DeepGemmUnavailable, match="SM86"):
            fp8_dit_linear.resolve_backend(torch.device("cuda", 0))

    @requires_backend
    def test_an_unpinned_deepgemm_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        if torch.cuda.get_device_capability(0) != (10, 0):
            pytest.skip("SM100 contract only")
        monkeypatch.setattr(dgmod, "SM100_VERSION", "0.0.0-not-a-build")
        monkeypatch.setattr(dgmod, "_allow_unpinned", lambda: False)
        dgmod._require_sm100.cache_clear()
        try:
            with pytest.raises(dgmod.DeepGemmUnavailable, match="validated against"):
                dgmod.require_deepgemm_sm100(0)
        finally:
            dgmod._require_sm100.cache_clear()

    @requires_backend
    def test_a_missing_symbol_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dgmod, "SM100_REQUIRED_SYMBOLS", ("fp8_gemm_nt", "not_a_symbol"))
        dgmod._require_sm100.cache_clear()
        try:
            if torch.cuda.get_device_capability(0) == (10, 0):
                with pytest.raises(dgmod.DeepGemmUnavailable, match="not_a_symbol"):
                    dgmod.require_deepgemm_sm100(0)
        finally:
            dgmod._require_sm100.cache_clear()

    @requires_backend
    @pytest.mark.parametrize("shape", [(BLOCK, BLOCK + 1), (BLOCK + 1, BLOCK)])
    def test_a_shape_off_the_block_grid_raises(self, shape: tuple[int, int]) -> None:
        with pytest.raises(ValueError, match="multiples of"):
            Fp8DitLinear.from_dense(
                torch.zeros(*shape, device="cuda", dtype=torch.bfloat16) + 0.1
            )


@requires_backend
class TestAgainstTheGolden:
    @requires_replay_kernel
    @pytest.mark.parametrize("name", list(SHAPES))
    def test_the_replay_quantizer_emits_the_golden_bytes(self, name: str) -> None:
        width = SHAPES[name][1]
        op = Fp8DitLinear.from_dense(_weight(SHAPES[name]))
        x = _rows(37, width, seed=2)
        _, scales = op.quantize(x)
        replayed, used = op.quantize(x, scales)
        assert used is scales
        assert torch.equal(_bytes(replayed), _bytes(apply_scales(x, scales)))

    @requires_replay_kernel
    def test_the_replay_quantizer_saturates_like_the_golden(self) -> None:
        op = Fp8DitLinear.from_dense(_weight(SHAPES["to_q"]))
        x = _rows(8, SHAPES["to_q"][1], seed=3)
        x[0, 0], x[1, 1] = 1e4, -1e4
        small = op.quantize(x * 1e-3)[1]
        got, _ = op.quantize(x, small)
        assert torch.equal(_bytes(got), _bytes(apply_scales(x, small)))

    @pytest.mark.parametrize("name", list(SHAPES))
    def test_the_gemm_sits_inside_the_forward_error_bound(self, name: str) -> None:
        shape = SHAPES[name]
        w = _weight(shape)
        op, golden = Fp8DitLinear.from_dense(w), Fp8DitLinearOp.from_dense(w)
        x = _rows(64, shape[1], seed=4)
        q, scales = op.quantize(x)
        got = op.forward_fp32(q, scales)
        want = golden.forward_fp32(q, scales)
        exact = dequantize_activation(q, scales).double() @ dequantize_weight_blocks(
            op.qw, op.sw
        ).double().t()
        scale = float(exact.abs().max())
        # Both add the same exact products; only the order differs. K additions of FP32
        # cannot drift by more than ~K * 2^-24 of the largest partial sum.
        bound = 4.0 * shape[1] * 2.0**-24 * scale
        assert float((got.double() - exact).abs().max()) < bound
        assert float((want.double() - exact).abs().max()) < bound
        assert torch.equal(op.forward_quantized(q, scales), got.to(torch.bfloat16))

    @pytest.mark.parametrize("name", ["to_q", "ff_down"])
    def test_the_backward_matches_the_golden_formulas(self, name: str) -> None:
        shape = SHAPES[name]
        w = _weight(shape)
        op, golden = Fp8DitLinear.from_dense(w), Fp8DitLinearOp.from_dense(w)
        x = _rows(48, shape[1], seed=5)
        q, scales = op.quantize(x)
        dy = _rows(48, shape[0], seed=6) * 0.1
        for got, want, label in (
            (op.backward_dx(dy), golden.backward_dx(dy), "dx"),
            (op.backward_dw(dy, q, scales), golden.backward_dw(dy, q, scales), "dw"),
        ):
            scale = max(float(want.abs().max()), 1e-6)
            assert float((got - want).abs().max()) < 1e-4 * scale, label

    @requires_ordered_gemm
    def test_the_ordered_fp32_gemm_is_byte_equal_to_the_golden(self) -> None:
        gen = torch.Generator(device="cuda").manual_seed(7)
        a = torch.randn(70, 300, generator=gen, device="cuda")
        b = torch.randn(40, 300, generator=gen, device="cuda")
        bias = torch.randn(40, generator=gen, device="cuda")
        got = fp8_dit_linear.ordered_linear_fp32(a, b, bias)
        assert torch.equal(got, ordered_matmul_fp32(a, b.t(), bias))
        assert torch.equal(
            fp8_dit_linear.ordered_linear_fp32(a, b), ordered_matmul_fp32(a, b.t())
        )

    @requires_ordered_gemm
    def test_the_ordered_fp32_gemm_keeps_the_leading_shape(self) -> None:
        gen = torch.Generator(device="cuda").manual_seed(8)
        x = torch.randn(2, 5, 256, generator=gen, device="cuda")
        w = torch.randn(128, 256, generator=gen, device="cuda")
        out = fp8_dit_linear.ordered_linear_fp32(x, w)
        assert tuple(out.shape) == (2, 5, 128)
        assert torch.equal(out.reshape(-1, 128), ordered_matmul_fp32(x.reshape(-1, 256), w.t()))


@requires_backend
class TestBatchInvariance:
    @staticmethod
    def _layouts(row: torch.Tensor) -> list[tuple[str, torch.Tensor, int]]:
        width = row.shape[0]
        extreme = torch.full_like(row, 1e4)
        return [
            ("alone", row[None], 0),
            ("pair", torch.cat([row[None], _rows(1, width, seed=21)]), 0),
            ("position 5 of 6", torch.cat([_rows(5, width, seed=22), row[None]]), 5),
            (
                "length 300",
                torch.cat([_rows(129, width, seed=23), row[None], _rows(170, width, seed=24)]),
                129,
            ),
            (
                f"across the {DGRAD_ROWS}-row chunk",
                torch.cat(
                    [_rows(DGRAD_ROWS - 1, width, seed=25), row[None], _rows(64, width, seed=26)]
                ),
                DGRAD_ROWS - 1,
            ),
            ("beside 1e4", torch.cat([extreme[None], row[None], extreme[None]]), 1),
        ]

    @pytest.mark.parametrize("name", list(SHAPES))
    def test_the_forward_does_not_follow_the_batch(self, name: str) -> None:
        shape = SHAPES[name]
        op = Fp8DitLinear.from_dense(_weight(shape))
        row = _rows(1, shape[1], seed=20)[0]
        ref_q, ref_s = op.quantize(row[None])
        ref_y = op.forward_quantized(ref_q, ref_s)
        ref_f32 = op.forward_fp32(ref_q, ref_s)
        for label, batch, index in self._layouts(row):
            q, s = op.quantize(batch)
            assert torch.equal(_bytes(q[index : index + 1]), _bytes(ref_q)), label
            assert torch.equal(s[index : index + 1].contiguous(), ref_s[:1].contiguous()), label
            assert torch.equal(op.forward_quantized(q, s)[index : index + 1], ref_y), label
            assert torch.equal(op.forward_fp32(q, s)[index : index + 1], ref_f32), label

    @pytest.mark.parametrize("name", ["to_q", "ff_down"])
    def test_the_dx_backward_does_not_follow_the_batch(self, name: str) -> None:
        shape = SHAPES[name]
        op = Fp8DitLinear.from_dense(_weight(shape))
        row = _rows(1, shape[0], seed=27)[0] * 0.1
        reference = op.backward_dx(row[None])
        for label, batch, index in self._layouts(row):
            got = op.backward_dx(batch)
            assert torch.equal(got[index : index + 1], reference), label

    @requires_replay_kernel
    def test_the_per_tensor_control_breaks_where_the_group_recipe_holds(self) -> None:
        shape = SHAPES["to_q"]
        op = Fp8DitLinear.from_dense(_weight(shape))
        row = _rows(1, shape[1], seed=28)[0]
        crowd = torch.cat([torch.full_like(row, 1e4)[None], row[None]])
        alone_q, _ = op.quantize(row[None], per_tensor_scales(row[None]))
        crowd_q, _ = op.quantize(crowd, per_tensor_scales(crowd))
        assert not torch.equal(_bytes(crowd_q[1:]), _bytes(alone_q))
        group_alone = op.quantize(row[None])[0]
        group_crowd = op.quantize(crowd)[0]
        assert torch.equal(_bytes(group_crowd[1:]), _bytes(group_alone))

    @requires_replay_kernel
    def test_a_recorded_rollout_replays_bitwise_in_another_batch(self) -> None:
        """The N3 property through the CUDA op, one linear at a time."""

        shape = SHAPES["ff_up"]
        op = Fp8DitLinear.from_dense(_weight(shape))
        row = _rows(1, shape[1], seed=29)[0]
        rollout = torch.cat([row[None], torch.full_like(row, 1e4)[None]])
        recorded_s = per_tensor_scales(rollout)
        recorded_q, _ = op.quantize(rollout, recorded_s)
        recorded_y = op.forward_quantized(recorded_q, recorded_s)
        replay_q, replay_s = op.quantize(row[None], recorded_s[:1].contiguous())
        assert torch.equal(_bytes(replay_q), _bytes(recorded_q[:1]))
        assert torch.equal(op.forward_quantized(replay_q, replay_s), recorded_y[:1])
        fresh_q, fresh_s = op.quantize(row[None], per_tensor_scales(row[None]))
        assert not torch.equal(_bytes(fresh_q), _bytes(recorded_q[:1]))


@requires_backend
class TestRunToRun:
    @pytest.mark.parametrize("name", ["to_out", "ff_up"])
    def test_repeating_a_call_gives_the_same_bytes(self, name: str) -> None:
        shape = SHAPES[name]
        op = Fp8DitLinear.from_dense(_weight(shape))
        x = _rows(512, shape[1], seed=30)
        q, s = op.quantize(x)
        first = op.forward_fp32(q, s)
        dy = _rows(512, shape[0], seed=31) * 0.1
        first_dx, first_dw = op.backward_dx(dy), op.backward_dw(dy, q, s)
        for _ in range(3):
            assert torch.equal(op.forward_fp32(*op.quantize(x)), first)
            assert torch.equal(op.backward_dx(dy), first_dx)
            assert torch.equal(op.backward_dw(dy, q, s), first_dw)
