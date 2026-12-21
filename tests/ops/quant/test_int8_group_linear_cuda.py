# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA grouped INT8 linear: byte-equal to the CPU golden, forward and backward.

BF16 outputs are compared as bits, so signed zeros count.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from rl_engine.kernels.ops.cuda.quant.int8_group_linear import (
    Int8GroupLinear,
    Int8GroupLinearCudaOp,
)
from rl_engine.kernels.ops.pytorch.quant.int8_group_linear import (
    GROUP_SIZE,
    int8_group_linear,
    int8_group_linear_dx,
    int8_group_prepare_weight,
    int8_group_quantize,
    int8_group_quantize_grad,
)


def _kernel_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability() != (10, 0):
        return False
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError:
        return False
    return hasattr(ext, "int8_group_gemm")


requires_kernel = pytest.mark.skipif(
    not _kernel_available(), reason="needs a B200 build with KERNEL_ALIGN_INT8_SM100=1"
)

# (rows, out_features, in_features): block edges, the 128-column split, long rows.
SHAPES = [
    (1, 8, 256),
    (127, 64, 256),
    (129, 72, 1536),
    (257, 320, 768),
    (300, 1536, 1536),
    (1025, 8960, 1536),
    (513, 1536, 8960),
    (130, 448, 14336),
    (64, 256, 28672),
]
GRAD_SHAPES = [(1, 256, 256), (129, 512, 768), (300, 1536, 1536), (257, 8960, 1536)]


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().cpu().contiguous()
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _assert_same(got, want, label: str) -> None:
    got, want = _bits(got), _bits(want)
    assert got.shape == want.shape and got.dtype == want.dtype, label
    differ = int((got != want).sum())
    assert differ == 0, f"{label}: {differ} of {got.numel()} values differ"


def _grouped_randn(rows, columns, low, high, gen):
    spread = torch.exp2(torch.randint(low, high, (rows, columns // GROUP_SIZE, 1), generator=gen))
    x = torch.randn(rows, columns // GROUP_SIZE, GROUP_SIZE, generator=gen) * spread
    x = x.view(rows, columns)
    if rows > 16:
        x[3] = 0.0
        x[5, :GROUP_SIZE] = 0.0
        x[7] = 100.0
        x[8] = -100.0
        x[9] = 1.0e-39  # BF16 subnormals
        x[10, ::2] = -0.0
        x[11] = 3.0e38
        x[12, 1] = 127.5 * 2.0**-3
    return x.bfloat16()


def _weight(out, channels, gen):
    w = torch.randn(out, channels, generator=gen)
    w *= torch.exp2(torch.randint(-3, 3, (out, 1), generator=gen))
    w[0] = 1.0
    w[1] = -1.0
    w[2] = 0.0
    return w.bfloat16(), torch.randn(out, generator=gen).bfloat16()


@requires_kernel
@pytest.mark.parametrize("shape", SHAPES)
def test_forward_matches_golden(shape):
    rows, out, channels = shape
    gen = torch.Generator().manual_seed(rows)
    w, bias = _weight(out, channels, gen)
    x = _grouped_randn(rows, channels, -14, 4, gen)
    golden = int8_group_prepare_weight(w, bias)
    op = Int8GroupLinearCudaOp(w.cuda(), bias.cuda())
    _assert_same(op.weight.qw, golden.qw, "weight bytes")
    _assert_same(op.weight.scale, golden.scale, "weight scales")
    assert op.weight.cap == golden.cap
    want = int8_group_quantize(x, golden)
    for name, a, b in zip(("q", "base", "shift"), op.quantize(x.cuda()), want):
        _assert_same(a, b, name)
    _assert_same(op.forward(x.cuda()), int8_group_linear(x, golden), "output")


@requires_kernel
@pytest.mark.parametrize("shape", GRAD_SHAPES)
def test_dx_matches_golden(shape):
    rows, out, channels = shape
    gen = torch.Generator().manual_seed(rows)
    w, _ = _weight(out, channels, gen)
    dy = _grouped_randn(rows, out, -44, -14, gen)
    golden = int8_group_prepare_weight(w)
    op = Int8GroupLinearCudaOp(w.cuda())
    want = int8_group_quantize_grad(dy, golden)
    for name, a, b in zip(("q", "base", "shift"), op.quantize_grad(dy.cuda()), want):
        _assert_same(a, b, name)
    _assert_same(op.backward_dx(dy.cuda()), int8_group_linear_dx(dy, golden), "dx")


@requires_kernel
def test_a_row_ignores_the_batch_around_it():
    gen = torch.Generator().manual_seed(0)
    w, bias = _weight(1536, 1536, gen)
    x = _grouped_randn(700, 1536, -14, 4, gen).cuda()
    dy = _grouped_randn(700, 1536, -44, -14, gen).cuda()
    op = Int8GroupLinearCudaOp(w.cuda(), bias.cuda())
    for name, fn, v in (("output", op.forward, x), ("dx", op.backward_dx, dy)):
        want = fn(v)
        for rows in (1, 2, 31, 48, 120, 127, 128, 129, 160, 255, 256, 257, 511):
            _assert_same(fn(v[:rows]), want[:rows], f"{name} of the first {rows} rows")
        order = torch.randperm(700, device="cuda")
        mixed = v[order].clone()
        mixed[1::2] *= 0.25
        _assert_same(fn(mixed)[::2], want[order][::2], f"{name} after a shuffle")


@requires_kernel
def test_a_wrong_scale_shift_or_byte_is_detected():
    gen = torch.Generator().manual_seed(0)
    w, bias = _weight(256, 512, gen)
    x = _grouped_randn(40, 512, -14, 4, gen).cuda()
    op = Int8GroupLinearCudaOp(w.cuda(), bias.cuda())
    want, operand = _bits(op.forward(x)), op.quantize(x)
    shift = operand.shift.clone()
    shift[20, 1] ^= 1
    assert not torch.equal(_bits(op.gemm(operand._replace(shift=shift))), want)
    q = operand.q.clone()
    q[20, 511] = -q[20, 511] - 1
    assert not torch.equal(_bits(op.gemm(operand._replace(q=q))), want)
    op._scale = torch.full_like(op._scale, float(op._scale.mean()))
    assert not torch.equal(_bits(op.gemm(operand)), want)


@requires_kernel
@pytest.mark.parametrize("channels", [512, 8960])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_rows_stay_nonfinite_and_do_not_leak(bad, channels):
    gen = torch.Generator().manual_seed(0)
    w, bias = _weight(channels, channels, gen)
    op = Int8GroupLinearCudaOp(w.cuda(), bias.cuda())
    keep = torch.arange(40, device="cuda") != 21
    for fn, low, high in ((op.forward, -14, 4), (op.backward_dx, -44, -14)):
        v = _grouped_randn(40, channels, low, high, gen).cuda()
        want = fn(v)
        v[21, 300] = bad
        got = fn(v)
        assert not torch.isfinite(got[21]).any()
        _assert_same(got[keep], want[keep], "other rows")


@requires_kernel
@pytest.mark.parametrize("trainable", [False, True])
def test_module_gradients_match_golden(trainable):
    gen = torch.Generator().manual_seed(0)
    w, bias = _weight(512, 768, gen)
    linear = torch.nn.Linear(768, 512, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(w)
        linear.bias.copy_(bias)
    linear.requires_grad_(trainable)
    layer = Int8GroupLinear(linear)
    x = _grouped_randn(60, 768, -14, 4, gen)
    dy = _grouped_randn(60, 512, -44, -14, gen)
    x[11] = 0.0  # 3e38 would overflow dW
    leaf = x.cuda().view(3, 20, 768).requires_grad_()
    y = layer(leaf)
    y.backward(dy.cuda().view(3, 20, 512))

    golden = int8_group_prepare_weight(w, bias)
    _assert_same(y.view(60, 512), int8_group_linear(x, golden), "output")
    _assert_same(leaf.grad.view(60, 768), int8_group_linear_dx(dy, golden), "dx")
    if trainable:
        operand = int8_group_quantize(x, golden)
        exponent = (operand.base[:, None] + operand.shift.int()).double()
        x_hat = operand.q.double().view(60, -1, GROUP_SIZE) * torch.exp2(exponent)[..., None]
        for grad, want in (
            (layer.weight.grad, dy.double().t() @ x_hat.view(60, 768)),
            (layer.bias.grad, dy.double().sum(0)),
        ):
            assert (grad.cpu().double() - want).norm() / want.norm() < 4e-3
    else:
        assert layer.weight.grad is None


@requires_kernel
def test_module_follows_weight_updates():
    linear = torch.nn.Linear(256, 256, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    layer = Int8GroupLinear(linear)
    x = torch.randn(4, 256, device="cuda").bfloat16()
    before = layer(x)
    prepared = layer._op
    layer(x)
    assert layer._op is prepared  # a frozen weight is quantized once
    linear.weight.mul_(2.0)
    fresh = Int8GroupLinear(linear)(x)
    _assert_same(layer(x), fresh, "after an in-place update")
    assert not torch.equal(before, fresh)
    linear.weight.data.mul_(2.0)
    layer.refresh()
    _assert_same(layer(x), Int8GroupLinear(linear)(x), "after refresh")


@requires_kernel
def test_unsupported_inputs_are_rejected():
    with pytest.raises(RuntimeError, match="CUDA weight"):
        Int8GroupLinearCudaOp(torch.ones(256, 256))
    op = Int8GroupLinearCudaOp(torch.ones(8, 256, device="cuda"))
    with pytest.raises(TypeError, match="BF16"):
        op.forward(torch.ones(1, 256, device="cuda"))
    with pytest.raises(ValueError, match="multiple of 256"):
        op.backward_dx(torch.ones(1, 8, device="cuda", dtype=torch.bfloat16))
    empty = torch.empty(0, 256, device="cuda", dtype=torch.bfloat16)
    assert op.forward(empty).shape == (0, 8)


def test_fails_closed_without_the_kernel():
    if _kernel_available():
        pytest.skip("the kernel is available")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with pytest.raises(RuntimeError):
        Int8GroupLinearCudaOp(torch.ones(256, 256, device=device))
