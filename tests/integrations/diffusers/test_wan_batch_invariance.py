# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.integrations.diffusers import check_batch_invariance, make_wan_batch_invariant
from rl_engine.integrations.diffusers.wan import DIRECT_ROWS


class RowSensitiveLinear(nn.Linear):
    """A linear layer whose last bits depend on the number of rows, as a GEMM's may."""

    def forward(self, x):
        out = super().forward(x)
        return out if x.shape[0] == 1 else out * (1 + 2**-20)


class TimeEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_1 = RowSensitiveLinear(8, dim)
        self.linear_2 = RowSensitiveLinear(dim, dim)
        self.rows = []

    def forward(self, sample, condition=None):
        self.rows.append(sample.shape[0])
        return self.linear_2(F.silu(self.linear_1(sample)))


class Processor:
    _attention_backend = None


class Attention(nn.Module):
    def __init__(self, dim, leak=False):
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.processor = Processor()
        self.leak = leak

    def forward(self, x):
        q = self.to_q(x).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, x.unsqueeze(1), x.unsqueeze(1)).squeeze(1)
        return out + x.mean(dim=0, keepdim=True) if self.leak else out


class ConditionEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.time_embedder = TimeEmbedder(dim)


class TinyWan(nn.Module):
    """The parts of the diffusers Wan interface that the switch touches."""

    def __init__(self, dim=16, leak=False):
        super().__init__()
        self.condition_embedder = ConditionEmbedder(dim)
        self.attn = Attention(dim, leak)

    def set_attention_backend(self, backend):
        if backend not in ("_native_efficient", "_native_math"):
            raise ValueError(backend)
        self.attn.processor._attention_backend = backend

    def forward(self, x, t):
        # One timestep per sample, or one per token flattened over the batch.
        temb = self.condition_embedder.time_embedder(torch.outer(t.flatten(), torch.arange(8.0)))
        return self.attn(x + temb.reshape(t.shape[0], -1, temb.shape[-1]))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _samples(n=3, tokens=5, per_token=False):
    steps = [torch.full((1, tokens if per_token else 1), 0.1 * (i + 1)) for i in range(n)]
    return [{"x": torch.randn(1, tokens, 16), "t": t} for t in steps]


def test_check_names_the_operators_that_depend_on_the_batch():
    report = check_batch_invariance(TinyWan(), _samples())
    assert not report.batch_invariant and not report.unexplained
    assert [op.name for op in report.differing_operators] == [
        "condition_embedder.time_embedder.linear_1",
        "condition_embedder.time_embedder.linear_2",
    ]
    checked = {op.name for op in report.operators}
    assert {"attn.to_q", "attn.scaled_dot_product_attention"} <= checked


def test_switch_makes_the_batch_match_and_keeps_the_single_sample_output():
    model, samples = TinyWan(), _samples()
    stock = model(**samples[0])
    with make_wan_batch_invariant(model, attention_backend="_native_math"):
        assert torch.equal(model(**samples[0]), stock)
        report = check_batch_invariance(model, samples)
    assert report.batch_invariant and not report.differing_operators
    assert not check_batch_invariance(model, samples).batch_invariant


def test_per_token_timesteps_run_once_per_distinct_value():
    tokens = DIRECT_ROWS + 1
    model, samples = TinyWan(), _samples(n=2, tokens=tokens, per_token=True)
    batch = {k: torch.cat([s[k] for s in samples]) for k in ("x", "t")}
    with make_wan_batch_invariant(model, attention_backend="_native_math"):
        alone = torch.cat([model(**s) for s in samples])
        model.condition_embedder.time_embedder.rows.clear()
        assert torch.equal(model(**batch), alone)
    assert model.condition_embedder.time_embedder.rows == [1, 1]


def test_gradients_reach_the_timestep_mlp():
    model, samples = TinyWan(), _samples(n=2, tokens=DIRECT_ROWS + 1, per_token=True)
    with make_wan_batch_invariant(model, attention_backend="_native_math"):
        model(**samples[0]).sum().backward()
    assert model.condition_embedder.time_embedder.linear_1.weight.grad.abs().sum() > 0


def test_operators_named_by_the_check_can_run_per_sample():
    model, samples = TinyWan(), _samples()
    model.attn.to_q = RowSensitiveLinear(16, 16)
    with make_wan_batch_invariant(model, attention_backend="_native_math"):
        report = check_batch_invariance(model, samples)
    names = [op.name for op in report.differing_operators]
    assert names == ["attn.to_q"] and not report.batch_invariant

    stock = model(**samples[0])
    with make_wan_batch_invariant(
        model, attention_backend="_native_math", per_sample=names
    ) as handle:
        assert handle.per_sample == ("attn.to_q",)
        assert torch.equal(model(**samples[0]), stock)
        assert check_batch_invariance(model, samples).batch_invariant
    assert "forward" not in vars(model.attn.to_q)


def test_per_sample_rejects_names_that_select_nothing():
    model = TinyWan()
    for names, error in ((["attn.to_x*"], ValueError), (["attn"], ValueError), ("attn", TypeError)):
        with pytest.raises(error):
            make_wan_batch_invariant(model, attention_backend="_native_math", per_sample=names)
    assert model.attn.processor._attention_backend is None


def test_restore_is_exact_and_idempotent():
    model = TinyWan()
    model.attn.processor._attention_backend = "_native_efficient"
    handle = make_wan_batch_invariant(model, attention_backend="_native_math")
    assert model.attn.processor._attention_backend == "_native_math"
    with pytest.raises(RuntimeError, match="already patched"):
        make_wan_batch_invariant(model, attention_backend="_native_math")
    handle.restore()
    handle.restore()
    assert model.attn.processor._attention_backend == "_native_efficient"
    assert "forward" not in vars(model.condition_embedder.time_embedder)


def test_rejected_backend_or_model_changes_nothing():
    model = TinyWan()
    with pytest.raises(ValueError):
        make_wan_batch_invariant(model, attention_backend="nope")
    assert "forward" not in vars(model.condition_embedder.time_embedder)
    with pytest.raises(TypeError, match="Wan transformer"):
        make_wan_batch_invariant(nn.Linear(2, 2), attention_backend="_native_math")


def test_check_reports_a_leak_outside_the_checked_operators():
    model = TinyWan(leak=True)
    with make_wan_batch_invariant(model, attention_backend="_native_math"):
        report = check_batch_invariance(model, _samples())
    assert report.unexplained and report.to_dict()["unexplained"]


def test_check_compares_bits_and_not_values():
    class SignedZero(nn.Module):
        def forward(self, x):
            return x * 0.0 if x.shape[0] == 1 else x * -0.0

    report = check_batch_invariance(SignedZero(), [{"x": torch.ones(1, 4)} for _ in range(2)])
    assert not report.batch_invariant


def test_benchmark_row_keeps_an_unexplained_difference_of_any_timestep():
    from benchmarks.models.benchmark_wan_batch_invariance import check_row

    leaking = TinyWan(leak=True)
    with make_wan_batch_invariant(leaking, attention_backend="_native_math"):
        bad = check_batch_invariance(leaking, _samples())
    clean = TinyWan()
    with make_wan_batch_invariant(clean, attention_backend="_native_math"):
        good = check_batch_invariance(clean, _samples())
    row = check_row([bad, good])
    assert row["unexplained"] and row["equal"] == 3 and row["total"] == 6


def test_an_operator_that_was_checked_in_one_call_only_is_listed():
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x):
            pooled = self.proj(x.mean((0, 1), keepdim=True)[0])  # one row: nothing to compare
            return self.proj(x) + pooled

    report = check_batch_invariance(Twice(), [{"x": torch.randn(1, 2, 4)} for _ in range(3)])
    assert report.not_checked == ("proj",) and [op.name for op in report.operators] == ["proj"]


def test_samples_with_other_arguments_are_refused():
    samples = _samples(2)
    samples[1]["guidance"] = torch.ones(1)
    for order in (samples, samples[::-1]):
        with pytest.raises(ValueError, match="guidance"):
            check_batch_invariance(TinyWan(), order)


def test_a_module_with_another_forward_is_left_alone():
    model, name = TinyWan(), "attn.to_q"
    module = model.get_submodule(name)
    module.forward = patched = module.forward  # set on the instance, as offloading hooks do
    with pytest.raises(RuntimeError, match=name):
        make_wan_batch_invariant(model, attention_backend="_native_math", per_sample=[name])
    assert vars(module)["forward"] is patched
    assert "forward" not in vars(model.condition_embedder.time_embedder)


def test_check_rejects_inputs_it_cannot_judge():
    model, samples = TinyWan(), _samples()
    with pytest.raises(ValueError, match="at least two"):
        check_batch_invariance(model, samples[:1])
    with pytest.raises(ValueError, match="leading dimension"):
        check_batch_invariance(model, [{**s, "x": s["x"][0]} for s in samples])
    model.drop = nn.Dropout(0.5)
    with pytest.raises(ValueError, match="dropout"):
        check_batch_invariance(model, samples)


@pytest.mark.parametrize("per_token", [False, True])
def test_real_diffusers_wan(per_token):
    diffusers = pytest.importorskip("diffusers")
    model = diffusers.WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=24,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        ffn_dim=64,
        num_layers=2,
    ).eval()
    steps = [500.0, 900.0]
    samples = [
        {
            "hidden_states": torch.randn(1, 4, 2, 8, 8),
            "timestep": torch.full((1, 32), t) if per_token else torch.tensor([t]),
            "encoder_hidden_states": torch.randn(1, 6, 16),
            "return_dict": False,
        }
        for t in steps
    ]
    stock = model(**samples[0])[0]
    with make_wan_batch_invariant(model, attention_backend="_native_math"):
        single = model(**samples[0])[0]
        report = check_batch_invariance(model, samples)
    assert torch.allclose(single, stock, rtol=1e-4, atol=1e-5)
    names = {op.name for op in report.operators}
    assert "blocks.1.attn2.scaled_dot_product_attention" in names
    assert not any("time_embedder" in op.name for op in report.differing_operators)
