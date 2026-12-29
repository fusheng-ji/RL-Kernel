# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The faults are small copies of public ones; see docs/validation/precision-parts.md."""

import copy

import pytest
import torch
from torch import nn

from rl_engine.validation.precision_parts import (
    PartRecord,
    compare_parts,
    match_tables,
    record_parts,
)

BF16 = torch.bfloat16
CONTENT = ("hidden_states", "text")


class Rotary(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (1e4 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids):
        angles = position_ids.float()[:, None].expand(-1, 1) @ self.inv_freq.float()[None]
        return angles.cos(), angles.sin()


class Scale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim) * 0.01)

    def forward(self, x):
        return (x.float() * (self.weight + 1.0)).to(x.dtype)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm, self.proj = Scale(dim), nn.Linear(dim, dim)

    def forward(self, x, temb, rotary_emb):
        cos, sin = rotary_emb
        h = self.norm(x) + temb
        a, b = h.chunk(2, dim=-1)
        h = torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).to(x.dtype)
        return x + self.proj(h)


class Model(nn.Module):
    def __init__(self, dim=16, layers=3):
        super().__init__()
        self.rope, self.time, self.text = Rotary(dim), nn.Linear(1, dim), nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(layers))

    def forward(self, hidden_states, text, timestep, position_ids):
        x = torch.zeros_like(hidden_states)  # reads only the shape
        x[...] = hidden_states + self.text(text).mean(0)
        temb = self.time(timestep.to(self.time.weight.dtype)[:, None])
        table = self.rope(position_ids)
        for block in self.blocks:
            x = block(x, temb, table)
        return x


def official(model):
    """BF16 weights; the norm weights and the rotary buffer stay in FP32."""

    model = copy.deepcopy(model)
    for name, parameter in model.named_parameters():
        if "norm" not in name:
            parameter.data = parameter.data.to(BF16)
    return model


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = Model()
    inputs = dict(
        hidden_states=torch.randn(40, 16, dtype=BF16),
        text=torch.randn(5, 16, dtype=BF16),
        timestep=torch.tensor([733.4]),
        position_ids=torch.arange(40) + 15000,
    )
    return model, official(model), inputs


def record(model, inputs, **options):
    with torch.no_grad(), record_parts(model, **options) as parts:
        model(**inputs)
    return parts


def check(reference, run, inputs, run_inputs=None):
    a = record(reference, inputs, content=CONTENT)
    return compare_parts(a, record(run, run_inputs or inputs, like=a))


def test_same_model_has_no_difference(setup):
    _, reference, inputs = setup
    report = check(reference, copy.deepcopy(reference), inputs)
    assert report.same and not report.not_found and report.compared > 20


def test_fixed_parts_are_found_without_a_list(setup):
    _, reference, inputs = setup
    parts = record(reference, inputs, content=CONTENT).parts
    fixed = {p.key for p in parts.values() if p.kind in ("input", "output")}
    assert {"timestep", "position_ids", "rope.output[0]", "blocks.2.rotary_emb[1]"} <= fixed
    # Tensors that depend on the weights or on the sample are not fixed.
    assert not {"hidden_states", "text.input", "blocks.0.x", "blocks.0.temb", "output"} & fixed


def test_rounded_buffer_is_the_first_difference(setup):
    model, reference, inputs = setup
    run = copy.deepcopy(reference)
    run.rope.inv_freq = run.rope.inv_freq.to(BF16)
    first = check(reference, run, inputs).differences[0]
    assert (first.first, first.kind, first.problem) == ("rope.inv_freq", "buffer", "rounded")
    assert first.rounded_to == "bfloat16"


def test_values_count_when_the_dtype_hides_the_rounding(setup):
    _, reference, inputs = setup
    run = copy.deepcopy(reference)
    run.rope.inv_freq = run.rope.inv_freq.to(BF16).float()  # rounded, then cast back
    first = check(reference, run, inputs).differences[0]
    assert (first.first, first.problem, first.dtype) == ("rope.inv_freq", "rounded", "float32")


def test_cast_at_the_block_boundary(setup):
    _, reference, inputs = setup
    run = copy.deepcopy(reference)
    for block in run.blocks:  # what FSDP2 does with cast_forward_inputs=True
        block.register_forward_pre_hook(
            lambda _, args: (*args[:2], tuple(t.to(BF16) for t in args[2]))
        )
    report = check(reference, run, inputs)
    assert [d.part for d in report.differences] == [
        "blocks.*.rotary_emb[0]",
        "blocks.*.rotary_emb[1]",
    ]
    assert all(d.problem == "rounded" and d.places == 3 for d in report.differences)


def test_rounded_input(setup):
    _, reference, inputs = setup
    run_inputs = {**inputs, "timestep": inputs["timestep"].to(BF16)}
    first = check(reference, reference, inputs, run_inputs).differences[0]
    assert (first.first, first.problem) == ("timestep", "rounded")
    assert first.max_abs == pytest.approx(1.4, abs=0.01)


def test_truncated_input_is_not_called_rounded(setup):
    _, reference, inputs = setup
    inputs["timestep"] = torch.tensor([900.0526])  # FP16 would also give 900
    run_inputs = {**inputs, "timestep": inputs["timestep"].long()}
    first = check(reference, reference, inputs, run_inputs).differences[0]
    assert (first.first, first.problem, first.dtype) == ("timestep", "values", "int64")


def test_autocast_inside_the_rotary_module(setup):
    _, reference, inputs = setup
    a = record(reference, inputs, content=CONTENT)
    with torch.autocast("cpu", BF16):
        b = record(copy.deepcopy(reference), inputs, like=a)
    first = compare_parts(a, b).differences[0]
    assert (first.first, first.problem) == ("rope.output[0]", "values")


def test_rounded_norm_weights(setup):
    model, reference, inputs = setup
    report = check(reference, copy.deepcopy(model).to(BF16), inputs)
    weights = [d for d in report.differences if d.kind == "parameter"]
    assert [(d.part, d.places) for d in weights] == [("blocks.*.norm.weight", 3)]


def test_weight_with_the_same_values_in_another_dtype(setup):
    _, reference, inputs = setup
    for block in reference.blocks:
        block.norm.weight.data = block.norm.weight.data.to(BF16).float()
    run = copy.deepcopy(reference)
    for block in run.blocks:
        block.norm.weight.data = block.norm.weight.data.to(BF16)
    (only,) = check(reference, run, inputs).differences
    assert (only.part, only.problem) == ("blocks.*.norm.weight", "dtype")


def test_the_rule_is_the_reference_and_not_fp32(setup):
    model, reference, inputs = setup
    rounded = copy.deepcopy(model).to(BF16)
    assert check(rounded, copy.deepcopy(rounded), inputs).same
    fine = copy.deepcopy(rounded)
    fine.rope.inv_freq = model.rope.inv_freq.clone()
    first = check(rounded, fine, inputs).differences[0]
    assert (first.first, first.problem) == ("rope.inv_freq", "more_precise")


class Wrapper(nn.Module):
    def __init__(self, module, name):
        super().__init__()
        self.name = name
        self.add_module(name, module)

    def forward(self, *args, **kwargs):
        return getattr(self, self.name)(*args, **kwargs)


def test_wrapped_modules_keep_their_names(setup):
    _, reference, inputs = setup
    run = copy.deepcopy(reference)
    for i, block in enumerate(run.blocks):
        block.proj = Wrapper(block.proj, "base_layer")
        run.blocks[i] = Wrapper(block, "_fsdp_wrapped_module")
    report = check(reference, Wrapper(run, "_orig_mod"), inputs)
    assert report.same and not report.not_found


@pytest.mark.parametrize("outer", ["_fsdp_wrapped_module", "module", "_orig_mod"])
def test_a_fault_is_found_in_a_wrapped_peft_model(setup, outer):
    _, reference, inputs = setup
    run = copy.deepcopy(reference)
    run.rope.inv_freq = run.rope.inv_freq.to(BF16)
    report = check(reference, Wrapper(Wrapper(Wrapper(run, "model"), "base_model"), outer), inputs)
    assert report.differences[0].first == "rope.inv_freq" and not report.not_found


def test_a_part_that_was_not_found_is_not_the_same(setup):
    _, reference, inputs = setup
    report = check(reference, Wrapper(copy.deepcopy(reference), "renamed"), inputs)
    assert report.not_found and not report.differences and not report.same


def test_arguments_caught_by_kwargs_keep_their_names(setup):
    _, reference, inputs = setup

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = reference

        def forward(self, hidden_states, **streams):
            return self.model(hidden_states, **streams)

    parts = record(Outer(), inputs, content=CONTENT).parts
    assert {"timestep", "position_ids"} <= set(parts) and "text" not in parts


def test_kernel_that_writes_through_a_pointer(setup):
    class Kernel(nn.Module):  # as fused CUDA kernels do: PyTorch sees only the allocation
        def forward(self, x):
            out = torch.empty_like(x)
            with torch.utils._python_dispatch._disable_current_modes():
                out.copy_(x * 2)
            return out.reshape(-1)

    class Filled(nn.Module):  # an allocation that PyTorch operators fill is still a fixed part
        def forward(self, x):
            table = torch.empty(4, 3)
            table[:, 0] = torch.arange(4)
            table[:, 1:] = 1.0
            return table

    class Small(nn.Module):
        def __init__(self):
            super().__init__()
            self.kernel, self.filled, self.after = Kernel(), Filled(), nn.Identity()

        def forward(self, x):
            return self.after(self.kernel(x) + 1.0).sum() + self.filled(x).sum()

    model, inputs = Small(), {"x": torch.randn(3, 4)}
    assert set(record(model, inputs, content=("x",)).parts) == {"filled.output"}


def test_recording_does_not_change_the_output(setup):
    _, reference, inputs = setup
    with torch.no_grad():
        plain = reference(**inputs)
        with record_parts(reference, content=CONTENT) as a:
            traced = reference(**inputs)
        with record_parts(reference, like=a):
            recorded = reference(**inputs)
    assert torch.equal(plain, traced) and torch.equal(plain, recorded)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in reference.modules())


def test_wrong_arguments(setup):
    _, reference, inputs = setup
    with pytest.raises(ValueError, match="content input 'latents'"):
        record(reference, inputs, content=("latents",))
    a = record(reference, inputs, content=CONTENT)
    with pytest.raises(ValueError, match="not both"):
        record_parts(reference, content=CONTENT, like=a)


def test_save_and_load(setup, tmp_path):
    _, reference, inputs = setup
    a = record(reference, inputs, content=CONTENT)
    a.save(tmp_path / "parts.pt")
    b = PartRecord.load(tmp_path / "parts.pt")
    assert compare_parts(a, b).same and list(a.parts) == list(b.parts)


def test_large_parts_are_sampled_at_the_same_places(setup):
    _, reference, inputs = setup
    a = record(reference, inputs, content=CONTENT, max_elements=50)
    b = record(reference, inputs, like=a, max_elements=50)
    assert compare_parts(a, b).same and a.parts["rope.output[0]"].values.numel() == 50
    with pytest.raises(ValueError, match="sampled"):
        a.adapt(r"^rope\.output", lambda t: t)


def test_other_layout_and_other_names(setup):
    _, reference, inputs = setup
    a = record(reference, inputs, content=CONTENT)

    class Packed(nn.Module):  # one table, half as wide, under another name
        def __init__(self, dtype):
            super().__init__()
            self.dtype, self.use, self.proj = dtype, nn.Identity(), nn.Linear(16, 16)

        def forward(self, latents, ids):
            cos, sin = reference.rope(ids)
            self.use(torch.cat((cos[:, ::2], sin[:, ::2]), dim=-1).to(self.dtype))
            return self.proj(latents)

    call = dict(latents=inputs["hidden_states"].float(), ids=inputs["position_ids"])
    for dtype, found in ((torch.float32, "exact"), (BF16, "rounded")):
        table, _ = match_tables(a, record(Packed(dtype), call, content=("latents",)))
        assert (table.part, table.found) == ("use.input", found)
    half = a.adapt(r"rope\.output", lambda t: t[:, ::2])
    assert half.parts["rope.output[0]"].shape == (40, 4)


class Masked(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        return (x[:, None] + self.mask).softmax(-1)


@pytest.mark.parametrize("fault", ["dropped", "other place", "nan", "none", "last bits"])
def test_infinite_values_do_not_hide_a_difference(fault):
    mask = torch.full((4, 4), float("-inf")).triu(1) + torch.eye(4) / 3
    other = mask.clone()
    if fault == "dropped":
        other = torch.zeros(4, 4)
    elif fault == "other place":
        other = mask.flip(0, 1)
    elif fault == "nan":
        other[0, 0] = float("nan")
    elif fault == "last bits":
        other[0, 0] += 1e-7
    x = {"x": torch.ones(2, 4)}
    a = record(Masked(mask), x, content=("x",))
    report = compare_parts(a, record(Masked(other), x, like=a))
    assert report.compared == 1 and report.same is (fault in ("none", "last bits"))
    assert {d.problem for d in report.differences} <= {"values"}


def test_nothing_recorded_is_not_the_same():
    assert not compare_parts(PartRecord({}), PartRecord({})).same
