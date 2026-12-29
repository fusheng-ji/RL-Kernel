# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""UpdateCheck on one process: what it reports, when it alerts, and what it refuses."""

from __future__ import annotations

import copy
import json
import logging

import pytest
import torch
from torch import nn

from rl_engine.validation.training_numerics import UpdateAlertKind, UpdateCheck, UpdateCheckConfig
from rl_engine.validation.training_numerics.layout import default_groups, pick_by_size

LOST, EPS = UpdateAlertKind.UPDATE_LOST, UpdateAlertKind.EPS_LIMITED
ALL = UpdateCheckConfig(tensors_per_group=1000, elements_per_group=1 << 40)


class Blocks(nn.Module):
    """Numbered layers with weights of a transformer's usual size (std 0.05)."""

    def __init__(self, layers: int = 6, width: int = 64, dtype: torch.dtype = torch.float32):
        super().__init__()
        generator = torch.Generator().manual_seed(1)
        self.blocks = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(layers))
        for p in self.parameters():
            p.data = (torch.randn(p.shape, generator=generator) * 0.05).to(dtype)


def set_grads(params, step: int, scale: float) -> None:
    """The same gradient for every dtype: a fixed direction plus noise."""

    for i, p in enumerate(params):
        fixed = torch.randn(p.shape, generator=torch.Generator().manual_seed(i))
        noise = torch.randn(p.shape, generator=torch.Generator().manual_seed(1000 * step + i))
        p.grad = ((fixed + noise) * scale).to(p.dtype)


def train(model, optimizer, updates: int, scale: float) -> None:
    for step in range(1, updates + 1):
        set_grads(model.parameters(), step, scale)
        optimizer.step()


def run(dtype, *, lr=1e-5, eps=1e-12, scale=1e-6, updates=10, config=None, **options):
    model = Blocks(dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=eps, **options)
    check = UpdateCheck(model.named_parameters(), optimizer, config)
    train(model, optimizer, updates, scale)
    return check.last_report


def kinds(report) -> set[UpdateAlertKind]:
    return {alert.kind for alert in report.alerts}


# --- the two planted faults, and the healthy runs ------------------------------------------------


def test_bf16_weights_at_a_low_lr_lose_the_update():
    report = run(torch.bfloat16)
    assert kinds(report) == {LOST}
    assert [a.group for a in report.alerts] == ["blocks.0-1", "blocks.2-3", "blocks.4-5"]
    assert all(g.kept_share < 0.25 for g in report.groups)
    assert "FP32" in report.alerts[0].suggestions[0]
    assert "stochastic rounding" in report.alerts[0].suggestions[1]


def test_too_large_eps_is_reported_with_a_better_value():
    report = run(torch.float32, eps=1e-4)
    assert kinds(report) == {EPS}
    assert all(g.eps_limited_share == 1.0 for g in report.groups)
    assert all(g.kept_share == pytest.approx(1.0, abs=1e-2) for g in report.groups)
    # Gradients are about 1e-6, so the advice is an eps near 1e-8.
    assert report.alerts[0].suggestions == ("lower eps to about 1e-08",)


def test_both_faults_together():
    assert kinds(run(torch.bfloat16, eps=1e-4)) == {LOST, EPS}


@pytest.mark.parametrize("eps, scale", [(1e-12, 1e-6), (1e-8, 1e-3)])
def test_normal_fp32_training_is_quiet(eps, scale, caplog):
    with caplog.at_level(logging.WARNING):
        report = run(torch.float32, eps=eps, scale=scale)
    assert report.alerts == () and not caplog.records
    assert all(g.kept_share == pytest.approx(1.0, abs=1e-3) for g in report.groups)
    assert all(g.eps_limited_share < 0.01 for g in report.groups)


def test_bf16_weights_at_a_high_lr_are_quiet():
    assert run(torch.bfloat16, lr=1e-2, scale=1e-3).alerts == ()


# --- the numbers ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [torch.optim.AdamW, torch.optim.Adam])
@pytest.mark.parametrize("path", [{"foreach": False}, {"foreach": True}, {"fused": True}])
def test_kept_share_matches_an_fp32_optimizer_fed_the_same_gradients(kind, path):
    """The reference shares no code with the check: a real FP32 optimizer from the same start."""

    model = Blocks(dtype=torch.bfloat16)
    start = [p.detach().float().clone() for p in model.parameters()]
    shadow = [nn.Parameter(w.clone()) for w in start]
    options = dict(lr=1e-4, eps=1e-10, weight_decay=0.01)
    optimizer = kind(model.parameters(), **options, **path)
    reference = kind(shadow, **options)
    check = UpdateCheck(model.named_parameters(), optimizer, ALL, group_fn=lambda name: "all")
    for step in range(1, 21):
        set_grads(model.parameters(), step, 1e-6)
        for p, q in zip(model.parameters(), shadow):
            q.grad = p.grad.float()
        optimizer.step()
        reference.step()
    stored = torch.cat([(p.float() - w).flatten() for p, w in zip(model.parameters(), start)])
    wanted = torch.cat([(q - w).flatten() for q, w in zip(shadow, start)])
    stored, wanted = stored.detach(), wanted.detach()
    (group,) = check.last_report.groups
    expected = float(stored @ wanted / (wanted @ wanted))
    assert 0.2 < expected < 1.3
    assert group.kept_share_total == pytest.approx(expected, abs=0.02)
    assert group.changed_share_total == pytest.approx(float((stored != 0).double().mean()))
    assert check.last_report.update == 20 and check.last_report.window_updates == 10


@pytest.mark.parametrize("kind", [torch.optim.AdamW, torch.optim.Adam])
def test_weight_decay_schedule_and_skipped_updates_are_part_of_the_intended_update(kind):
    model = Blocks(layers=2)
    params = list(model.parameters())
    optimizer = kind(params, lr=1e-2, eps=1e-10, weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5**step)
    check = UpdateCheck(model.named_parameters(), optimizer, ALL, group_fn=lambda name: name)
    for step in range(1, 11):
        set_grads(params, step, 1e-3)
        if step % 2:
            params[1].grad = None  # Adam leaves this one alone
        optimizer.step()
        schedule.step()
    for group in check.last_report.groups:
        assert group.kept_share == pytest.approx(1.0, abs=1e-4)
        assert group.update_cosine == pytest.approx(1.0, abs=1e-4)


def test_a_loaded_optimizer_state_and_its_new_lr_are_followed():
    """``load_state_dict`` replaces the param groups and the moments."""

    model = Blocks()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, eps=1e-12)
    check = UpdateCheck(model.named_parameters(), optimizer)
    train(model, optimizer, 5, 1e-6)
    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    optimizer.param_groups[0]["lr"] = 1e-3
    train(model, optimizer, 5, 1e-6)
    for group in check.last_report.groups:
        assert group.lr == 1e-3 and group.kept_share == pytest.approx(1.0, abs=1e-3)


def test_a_sample_is_close_to_all_elements():
    sampled = UpdateCheckConfig(tensors_per_group=2, elements_per_group=4096)
    few, every = run(torch.bfloat16, config=sampled), run(torch.bfloat16, config=ALL)
    for a, b in zip(few.groups, every.groups):
        assert a.sampled_elements == 4096 and b.sampled_elements == 2 * 64 * 64
        assert a.kept_share == pytest.approx(b.kept_share, abs=0.03)


def test_eps_share_follows_its_definition():
    model = nn.Linear(4, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-6)
    config = UpdateCheckConfig(report_interval=1, min_updates_to_alert=1)
    check = UpdateCheck(model.named_parameters(), optimizer, config)
    model.weight.grad = torch.tensor([[0.0, 1e-7, 5e-7, 1e-3]])
    optimizer.step()
    (group,) = check.last_report.groups
    assert group.zero_gradient_share == 0.25
    assert group.eps_limited_share == pytest.approx(2 / 3)  # the zero has no step to cut
    assert group.grad_below_eps_share == 0.75
    assert group.gradient_scale == pytest.approx((1e-7 * 5e-7 * 1e-3) ** (1 / 3), rel=1e-3)
    assert group.mean_step_over_lr == pytest.approx((1 / 11 + 1 / 3 + 1000 / 1001) / 4, rel=1e-3)


def test_changes_outside_the_optimizer_do_not_count():
    model = Blocks()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, eps=1e-12)
    check = UpdateCheck(model.named_parameters(), optimizer)
    train(model, optimizer, 5, 1e-6)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)  # e.g. a checkpoint load or an EMA swap
    train(model, optimizer, 5, 1e-6)
    assert check.last_report.alerts == ()
    assert all(g.kept_share == pytest.approx(1.0, abs=0.02) for g in check.last_report.groups)


# --- LoRA ----------------------------------------------------------------------------------------


class LoRALinear(nn.Module):
    def __init__(self, width: int, rank: int, generator: torch.Generator):
        super().__init__()
        self.base = nn.Linear(width, width, bias=False).requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(width, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, width, bias=False)})
        a = self.lora_A["default"].weight
        a.data = torch.randn(a.shape, generator=generator) / rank
        self.lora_B["default"].weight.data.zero_()

    def forward(self, x):
        return x + self.lora_B["default"](self.lora_A["default"](x))


def train_lora(dtype: torch.dtype, lr: float):
    generator = torch.Generator().manual_seed(3)
    model = nn.ModuleDict({"blocks": nn.ModuleList(LoRALinear(64, 8, generator) for _ in range(3))})
    model.to(dtype)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=lr, eps=1e-12)
    check = UpdateCheck(model.named_parameters(), optimizer)
    x = torch.randn(256, 64, generator=generator).to(dtype)
    y = torch.randn(256, 64, generator=generator).to(dtype)
    for _ in range(10):
        out = x
        for block in model["blocks"]:
            out = block(out)
        nn.functional.mse_loss(out, y).backward()
        optimizer.step()
        optimizer.zero_grad()
    return check.last_report


def test_lora_a_and_b_are_reported_apart():
    report = train_lora(torch.bfloat16, 1e-5)
    groups = {g.group: g for g in report.groups}
    assert set(groups) == {f"blocks.{i}/lora_{part}" for i in range(3) for part in "AB"}
    assert {a.group for a in report.alerts} == {f"blocks.{i}/lora_A" for i in range(3)}
    # B starts at zero, where BF16 is fine enough for any step.
    assert all(groups[f"blocks.{i}/lora_B"].kept_share > 0.9 for i in range(3))


def test_fp32_lora_is_quiet_although_a_has_no_gradient_at_first():
    report = train_lora(torch.float32, 1e-5)
    assert report.alerts == ()


# --- no side effects -----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_training_and_the_global_generator_are_bitwise_unchanged(dtype):
    def result(attach: bool):
        torch.manual_seed(0)
        model = Blocks(dtype=dtype)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        config = UpdateCheckConfig(elements_per_group=100)
        check = UpdateCheck(model.named_parameters(), optimizer, config) if attach else None
        train(model, optimizer, 12, 1e-6)
        assert check is None or check.last_report is not None
        return copy.deepcopy(model.state_dict()), optimizer.state_dict(), torch.rand(4)

    plain, watched = result(False), result(True)
    assert all(torch.equal(plain[0][k], watched[0][k]) for k in plain[0])
    for k, state in plain[1]["state"].items():
        assert all(torch.equal(v, watched[1]["state"][k][n]) for n, v in state.items())
    assert torch.equal(plain[2], watched[2])


def test_close_and_reset():
    model = Blocks()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    seen = []
    check = UpdateCheck(model.named_parameters(), optimizer, on_report=seen.append)
    train(model, optimizer, 9, 1e-6)
    check.reset()
    train(model, optimizer, 9, 1e-6)
    assert seen == []
    train(model, optimizer, 1, 1e-6)
    assert [r.update for r in seen] == [10]
    check.close()
    train(model, optimizer, 20, 1e-6)
    assert len(seen) == 1


# --- report and layout ---------------------------------------------------------------------------


def test_report_is_json_and_gives_flat_metrics(caplog):
    with caplog.at_level(logging.WARNING):
        report = run(torch.bfloat16)
    data = json.loads(json.dumps(report.to_dict()))
    assert data["schema_version"] == "training-update-check/v1"
    assert data["alerts"][0]["kind"] == "update_lost"
    assert data["groups"][0]["kept_share"] == report.groups[0].kept_share
    metrics = report.metrics()
    assert metrics["update_check/alerts"] == 3.0
    assert metrics["update_check/blocks.0-1/kept_share"] == report.groups[0].kept_share
    assert len(caplog.records) == 3 and "blocks.0-1" in caplog.text


def test_default_groups():
    names = [f"blocks.{i}.attn.to_q.lora_{p}.default.weight" for i in range(7) for p in "AB"]
    names += ["proj_out.weight", "refiner.0.ffn.0.weight", "refiner.1.ffn.0.weight"]
    group = default_groups(names, 3)
    assert group(names[0]) == "blocks.0-1/lora_A" and group(names[13]) == "blocks.4-6/lora_B"
    assert group("proj_out.weight") == "other"
    assert group("refiner.1.ffn.0.weight") == "refiner.0-1"  # too few layers to split


def test_large_parameters_are_always_picked_and_stand_for_themselves():
    assert pick_by_size([5, 7], 8, seed=0) == [(0, 5.0), (1, 7.0)]
    for seed in range(20):
        picked = dict(pick_by_size([1, 1000, 2, 1000, 3], 3, seed))
        assert len(picked) == 3 and picked[1] == picked[3] == 1000.0
        assert sum(picked.values()) == 2006.0  # the third one stands for the three small ones


def test_a_stack_of_equal_layers_is_not_sampled_at_one_position():
    """16 layers of 7 parameters and 8 places: evenly spaced picks would all be the same kind."""

    layer = [4, 4, 4, 4, 4, 8, 8]
    sizes, value = layer * 16, [1, 0, 0, 0, 0, 1, 0] * 16
    truth = sum(s * v for s, v in zip(sizes, value)) / sum(sizes)
    draws = [
        sum(w * value[i] for i, w in pick_by_size(sizes, 8, seed)) / sum(sizes)
        for seed in range(400)
    ]
    assert len(set(draws)) > 1
    assert sum(draws) / len(draws) == pytest.approx(truth, abs=0.03)
    assert all(len(pick_by_size(sizes, 8, seed)) == 8 for seed in range(400))


def test_a_sample_of_the_tensors_estimates_the_whole_group():
    """Half of the tensors get a gradient too small for eps; every second one is followed."""

    def report(config):
        model = nn.ParameterList(torch.full((n,), 0.1) for n in [64, 64, 192, 192] * 32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-6)
        check = UpdateCheck(model.named_parameters(), optimizer, config, group_fn=lambda _: "all")
        for _ in range(10):
            for i, p in enumerate(model):
                p.grad = torch.full_like(p, 1e-8 if i % 4 in (0, 2) else 1e-4)
            optimizer.step()
        return check.last_report.groups[0]

    every, half = report(ALL), report(UpdateCheckConfig(tensors_per_group=64))
    assert (every.tensors, half.tensors) == (128, 64)
    assert every.eps_limited_share == pytest.approx(0.5)
    assert half.eps_limited_share == pytest.approx(0.5, abs=0.1)
    assert half.intended_update_norm == pytest.approx(every.intended_update_norm, rel=0.1)


# --- refused -------------------------------------------------------------------------------------


class MyAdamW(torch.optim.AdamW):
    pass


def test_other_optimizers_are_refused():
    model = Blocks()
    for optimizer in (torch.optim.SGD(model.parameters(), lr=1.0), MyAdamW(model.parameters())):
        with pytest.raises(TypeError, match="Adam"):
            UpdateCheck(model.named_parameters(), optimizer)
    with pytest.raises(ValueError, match="amsgrad"):
        UpdateCheck(model.named_parameters(), torch.optim.AdamW(model.parameters(), amsgrad=True))


def test_unsupported_weights_are_refused():
    model = Blocks(dtype=torch.float16)
    with pytest.raises(TypeError, match="float16"):
        UpdateCheck(model.named_parameters(), torch.optim.AdamW(model.parameters()))

    class Subclass(torch.Tensor):
        pass

    odd = nn.Parameter(torch.zeros(4).as_subclass(Subclass))
    with pytest.raises(TypeError, match="Subclass"):
        UpdateCheck([("odd", odd)], torch.optim.AdamW([odd]))


def test_separate_master_weights_need_their_own_names():
    model = Blocks(dtype=torch.bfloat16)
    masters = [nn.Parameter(p.detach().float()) for p in model.parameters()]
    optimizer = torch.optim.AdamW(masters)
    with pytest.raises(ValueError, match="master weights"):
        UpdateCheck(model.named_parameters(), optimizer)
    UpdateCheck(zip([n for n, _ in model.named_parameters()], masters), optimizer)


@pytest.mark.parametrize(
    "options",
    [
        {"report_interval": 5},
        {"report_interval": 0, "min_updates_to_alert": 0},
        {"min_kept_share": 1.5},
        {"tensors_per_group": 0},
    ],
)
def test_bad_config_is_refused(options):
    with pytest.raises(ValueError):
        UpdateCheckConfig(**options)


@pytest.mark.parametrize("where", ["gradient", "weight"])
def test_training_that_became_nan_is_an_alert(where):
    model = Blocks()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    check = UpdateCheck(model.named_parameters(), optimizer)
    for step in range(1, 11):
        set_grads(model.parameters(), step, 1e-3)
        optimizer.step()
        if step == 6:
            for p in model.parameters():
                if where == "gradient":
                    optimizer.state[p]["exp_avg"].fill_(float("nan"))
                else:
                    p.data.fill_(float("nan"))
    report = check.last_report
    assert {a.group for a in report.alerts} == {g.group for g in report.groups}
    assert all(a.value == 0 and "not finite" in a.message for a in report.alerts)
