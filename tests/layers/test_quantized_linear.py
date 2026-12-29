# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The ``nn.Linear`` replacement of the 8-bit linears, on the CPU references."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from rl_engine.layers.quantized_linear import QuantizedLinear, set_source, swap_linears
from rl_engine.reference.gemm import int8_group_linear as int8
from rl_engine.reference.gemm.fp8_dit_linear import Fp8DitLinearOp
from rl_engine.validation.common.batch_invariance import bits_equal


class Int8Op:
    """The reference functions behind the op interface."""

    def __init__(self, weight, bias):
        self.weight = int8.int8_group_prepare_weight(weight, bias)

    def quantize(self, x):
        return int8.int8_group_quantize(x, self.weight)

    def gemm(self, operand):
        return int8.int8_group_gemm(operand, self.weight)

    def prepare_backward(self):
        int8.check_group_channels("out_features", self.weight.qw.shape[0])

    def backward_dx(self, dy):
        return int8.int8_group_linear_dx(dy, self.weight)

    def backward_dw(self, dy, operand):
        return int8.int8_group_linear_dw(dy, int8.Int8GroupOperand(*operand))


OPS = {"fp8": Fp8DitLinearOp.from_dense, "int8": Int8Op}


def _linear(n=256, k=256, bias=True) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(k, n, bias=bias, dtype=torch.bfloat16).requires_grad_(False)


def _x(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(1)).to(dtype)


@pytest.mark.parametrize("fmt", OPS)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("share", [True, False])
def test_output_and_dx_are_those_of_the_op(fmt, bias, share):
    linear = _linear(bias=bias)
    layer = QuantizedLinear(linear, OPS[fmt], share_weight=share)
    op = OPS[fmt](linear.weight, linear.bias)
    x, dy = _x(2, 3, 256).requires_grad_(), _x(2, 3, 256)
    y = layer(x)
    y.backward(dy)
    assert bits_equal(y.view(6, 256), op.gemm(op.quantize(x.detach().view(6, 256))))
    assert bits_equal(x.grad.view(6, 256), op.backward_dx(dy.view(6, 256)).bfloat16())


@pytest.mark.parametrize("fmt", OPS)
def test_an_fp32_input_is_rounded_to_bf16_and_gets_fp32_back(fmt):
    layer, x = QuantizedLinear(_linear(), OPS[fmt]), _x(4, 256, dtype=torch.float32)
    y = layer(x)
    assert y.dtype == torch.float32 and torch.equal(y, layer(x.bfloat16()).float())


def test_a_frozen_weight_is_quantized_once_and_again_after_an_update():
    linear, x = _linear(), _x(4, 256)
    layer = QuantizedLinear(linear, Int8Op)
    before, op = layer(x), layer.op
    layer(x)
    assert layer.op is op
    linear.weight.mul_(2.0)
    updated = layer(x)
    assert bits_equal(updated, QuantizedLinear(linear, Int8Op)(x))
    assert not bits_equal(updated, before)
    linear.weight.data.mul_(2.0)  # not visible in the version counter
    layer.refresh()
    assert bits_equal(layer(x), QuantizedLinear(linear, Int8Op)(x))


def test_a_trainable_weight_learns():
    linear, x = _linear().requires_grad_(True), _x(4, 256)
    layer = QuantizedLinear(linear, Int8Op)
    before, dy = layer(x), _x(4, 256)
    before.backward(dy)
    op = Int8Op(linear.weight, linear.bias)
    assert bits_equal(linear.weight.grad, op.backward_dw(dy, op.quantize(x)))
    torch.testing.assert_close(linear.bias.grad.float(), dy.float().sum(0), rtol=1e-2, atol=1e-2)
    torch.optim.SGD(layer.parameters(), lr=1.0).step()
    assert not bits_equal(layer(x), before)


def test_training_a_format_without_a_weight_gradient_is_refused():
    layer = QuantizedLinear(_linear().requires_grad_(True), OPS["fp8"])
    with pytest.raises(TypeError, match="cannot train its weight"):
        layer(_x(4, 256))
    with torch.no_grad():
        layer(_x(4, 256))


def test_a_backward_that_cannot_run_is_refused_in_the_forward():
    layer = QuantizedLinear(_linear(n=8), Int8Op)
    layer(_x(4, 256))
    with pytest.raises(ValueError, match="multiple of 256"):
        layer(_x(4, 256).requires_grad_())


def test_dropping_the_dense_weight_leaves_no_parameter():
    layer = QuantizedLinear(_linear(), OPS["fp8"], share_weight=False)
    assert list(layer.parameters()) == []


def test_a_source_quantizes_instead_of_the_op():
    calls = []

    class Source:
        def quantize(self, name, op, x):
            calls.append((name, x.requires_grad))
            return op.quantize(x)

    model = nn.Sequential(QuantizedLinear(_linear(), OPS["fp8"], name="first"), nn.ReLU())
    want = model(_x(4, 256))
    assert set_source(model, Source()) == 1
    assert bits_equal(model(_x(4, 256).requires_grad_()), want) and calls == [("first", False)]


def test_swap_linears_names_what_it_kept():
    model = nn.Sequential(_linear(), nn.ModuleDict({"inner": _linear()}), _linear(n=100))

    def make(name, linear):
        if linear.out_features % 128:
            return f"{linear.out_features} outputs"
        return QuantizedLinear(linear, OPS["fp8"], name=name)

    replaced, kept = swap_linears(model, make)
    assert (replaced, kept) == (["0", "1.inner"], {"2": "100 outputs"})
    assert model[1]["inner"].name == "1.inner" and type(model[2]) is nn.Linear
