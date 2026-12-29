# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""What the comparison says about gradients that are wrong in a known way, without any ranks."""

from __future__ import annotations

import json
import math

import pytest
import torch
from torch import nn

from rl_engine.validation.parallel_gradients import (
    GradientCheckConfig,
    GradientSnapshot,
    capture_gradients,
    compare_gradients,
    name_factor,
    probe_gradients,
)
from tests.validation.parallel_gradients import tiny_wan


def snapshot(**changes) -> GradientSnapshot:
    generator = torch.Generator().manual_seed(0)
    grads = {n: torch.randn(6, 7, generator=generator) for n in ("first", "second", "third")}
    grads.update(changes)
    return GradientSnapshot({n: g for n, g in grads.items() if g is not None})


def alerts(report) -> list[tuple]:
    return [(a.kind.value, a.factor, a.parameters) for a in report.alerts]


@pytest.mark.parametrize(
    "value, name",
    [
        (4.0, "x4 = sp or dp^2"),
        (3.97, "x4 = sp or dp^2"),
        (0.25, "/4 = sp or dp^2"),
        (2.0, "x2 = dp or sqrt(sp)"),
        (16.0, "x16 = sp^2"),
        (1 / math.sqrt(2), "/1.41 = sqrt(dp)"),
        (3.0, "x3"),
        (1.3, None),
        (-4.0, None),
        (math.inf, None),
    ],
)
def test_factors_are_named_by_the_axes(value, name):
    assert name_factor(value, {"dp": 2, "sp": 4, "cfg": 1}) == name


def test_equal_gradients_pass():
    report = compare_gradients(snapshot(), snapshot(), axes={"sp": 4}, reported_norm=None)
    assert report.passed and {p.verdict for p in report.parameters} == {"ok"}
    assert report.metrics()["parallel_gradients/alerts"] == 0


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda g: 4 * g, ("wrong_factor", "x4 = sp")),
        (lambda g: g / 4, ("wrong_factor", "/4 = sp")),
        (lambda g: -g, ("wrong_direction", None)),
        (lambda g: g.flip(0), ("wrong_direction", None)),
        (lambda g: g * float("nan"), ("wrong_direction", None)),
        (lambda g: None, ("missing", None)),
        (lambda g: 0 * g, ("missing", None)),
    ],
)
def test_one_wrong_parameter_is_named(change, expected):
    wrong = snapshot(second=change(snapshot().gradients["second"]))
    report = compare_gradients(snapshot(), wrong, axes={"sp": 4})
    assert alerts(report) == [(*expected, ("second",))]
    assert not report.passed and report.uniform_factor is None
    json.dumps(report.to_dict())


def test_a_gradient_only_the_parallel_run_has():
    report = compare_gradients(snapshot(second=None), snapshot(), axes={"sp": 2})
    assert alerts(report) == [("unexpected", None, ("second",))]


def test_one_factor_everywhere_is_one_alert():
    doubled = GradientSnapshot({n: 2 * g for n, g in snapshot().gradients.items()})
    report = compare_gradients(snapshot(), doubled, axes={"dp": 2})
    assert alerts(report) == [("wrong_factor", "x2 = dp", ("first", "second", "third"))]
    assert report.uniform_factor == pytest.approx(2)


def test_tiny_gradients_are_listed_and_not_judged():
    noise = 1e-9 * torch.ones(6, 7)
    report = compare_gradients(snapshot(second=noise), snapshot(second=-noise), axes={"sp": 2})
    assert report.passed and report.parameters[1].verdict == "negligible"


def test_a_wrong_reported_norm():
    own = math.sqrt(sum(g.double().square().sum() for g in snapshot().gradients.values()))
    assert compare_gradients(snapshot(), snapshot(), axes={"sp": 4}, reported_norm=own).passed
    report = compare_gradients(snapshot(), snapshot(), axes={"sp": 4}, reported_norm=2 * own)
    assert alerts(report) == [("wrong_norm", "x2 = sqrt(sp)", ())]
    # The norm of BF16 gradients is itself rounded to BF16.
    low = GradientSnapshot({n: g.bfloat16() for n, g in snapshot().gradients.items()})
    for reported, passes in ((1.003 * own, True), (math.sqrt(2) * own, False)):
        found = compare_gradients(snapshot(), low, axes={"dp": 2}, reported_norm=reported)
        assert found.passed is passes
    assert not compare_gradients(
        snapshot(), snapshot(), axes={"dp": 2}, reported_norm=1.003 * own
    ).passed


def test_a_layout_that_is_right_in_a_higher_precision_is_rounding():
    second = snapshot().gradients["second"]
    lossy = snapshot(second=second * (torch.arange(6) % 2)[:, None])
    kinds = {
        higher: compare_gradients(snapshot(), lossy, axes={"sp": 2}, higher_precision=run)
        for higher, run in {"right": snapshot(), "wrong": lossy}.items()
    }
    assert alerts(kinds["right"]) == [("rounding", None, ("second",))]
    assert alerts(kinds["wrong"]) == [("wrong_direction", None, ("second",))]


def test_the_tolerance_follows_the_precision():
    off = GradientSnapshot({n: 1.01 * g for n, g in snapshot().gradients.items()})
    assert not compare_gradients(snapshot(), off, axes={}).passed
    assert compare_gradients(snapshot(), off, axes={}, precision=torch.bfloat16).passed
    with pytest.raises(ValueError, match="no default tolerance"):
        compare_gradients(snapshot(), off, axes={}, precision=torch.float16)
    with pytest.raises(ValueError, match="tolerance must be in"):
        GradientCheckConfig(tolerance=0.5)


def test_shards_are_refused():
    with pytest.raises(ValueError, match="pass whole parameters"):
        compare_gradients(snapshot(), snapshot(second=torch.ones(3, 7)), axes={"sp": 2})


def test_a_snapshot_survives_the_disk(tmp_path):
    model = nn.Linear(3, 2)
    model.bias.requires_grad_(False)
    model(torch.ones(1, 3)).sum().backward()
    capture_gradients(model).save(tmp_path / "gradients.pt")
    loaded = GradientSnapshot.load(tmp_path / "gradients.pt")
    assert list(loaded.gradients) == ["weight"] and loaded.rank_spread == {"weight": 0.0}
    assert torch.equal(loaded.gradients["weight"], model.weight.grad)


def test_a_long_bf16_lookup_is_rounding():
    """One process is enough, and the most sensitive: more ranks make every sum shorter."""

    runs = {}
    for dtype in (torch.float32, torch.bfloat16):
        for fault in (None, "bf16_lookup"):
            model = tiny_wan.build(dtype)
            tiny_wan.loss_of(model, tiny_wan.Layout(fault=fault), tokens=2048).backward()
            runs[dtype, fault] = capture_gradients(model)
    reference = runs[torch.float32, None]
    options = dict(axes={"sp": 1}, higher_precision=runs[torch.float32, "bf16_lookup"])
    assert compare_gradients(reference, runs[torch.bfloat16, None], **options).passed
    report = compare_gradients(reference, runs[torch.bfloat16, "bf16_lookup"], **options)
    assert {a.kind.value for a in report.alerts} == {"rounding"}
    assert {n.split(".")[0] for a in report.alerts for n in a.parameters} == {"time"}


def test_the_probe_agrees_with_autograd_and_not_with_a_wrong_factor():
    model = tiny_wan.build()
    tiny_wan.loss_of(model).backward()
    names = ("blocks.0.to_v.weight", "head.weight")
    params = {n: p for n, p in model.named_parameters() if n in names}
    before = {n: p.detach().clone() for n, p in params.items()}
    grads = {n: p.grad for n, p in params.items()}
    grads["head.weight"] = 4 * params["head.weight"].grad
    probed = probe_gradients(lambda: tiny_wan.loss_of(model), params, grads, step=1e-4)
    assert probed["blocks.0.to_v.weight"].relative_error < 1e-5
    assert probed["head.weight"].relative_error == pytest.approx(3, abs=1e-4)
    assert max(p.uncertainty for p in probed.values()) < 1e-5
    assert all(torch.equal(p, before[n]) for n, p in params.items())
    with pytest.raises(TypeError, match="FP64"):
        probe_gradients(lambda: torch.zeros(()), {"w": torch.ones(2)}, {})


@pytest.mark.parametrize("value", [None, 0.0])
def test_a_comparison_without_a_gradient_does_not_pass(value):
    grads = {} if value is None else {"first": torch.full((2, 2), value)}
    assert not compare_gradients(GradientSnapshot(grads), GradientSnapshot(grads), axes={}).passed


@pytest.mark.parametrize("spread", [math.inf, math.nan])
def test_an_undefined_distance_between_the_ranks_is_judged(spread):
    found = snapshot(second=torch.zeros(6, 7))
    found.rank_spread["second"] = spread
    report = compare_gradients(snapshot(second=None), found, axes={"dp": 2})
    assert alerts(report) == [("ranks_differ", None, ("second",))]
