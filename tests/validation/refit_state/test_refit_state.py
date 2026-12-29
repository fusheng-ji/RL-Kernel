# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The refit state check on a toy engine: clean updates pass, four planted faults are located."""

from __future__ import annotations

import json
from collections import OrderedDict

import pytest
import torch
from torch import nn

from rl_engine.validation.common.wrapped_models import plain_name
from rl_engine.validation.refit_state import (
    RefitFindingKind,
    StateSnapshot,
    compare_states,
    snapshot_state,
    tensor_record,
)

CHANGED, MISSING, LEFTOVER, FLAG, OUTPUT, SOURCE = (
    RefitFindingKind.TENSOR_CHANGED,
    RefitFindingKind.TENSOR_MISSING,
    RefitFindingKind.TENSOR_LEFTOVER,
    RefitFindingKind.FLAG_CHANGED,
    RefitFindingKind.OUTPUT_CHANGED,
    RefitFindingKind.SOURCE_MISSING,
)


class LoRALinear(nn.Module):
    """Wraps a layer the way PEFT and vLLM do: the weight moves to ``base_layer``."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base_layer = base
        generator = torch.Generator().manual_seed(7)
        shape = base.weight.shape
        self.slots = (
            torch.randn(shape[0], 2, generator=generator),
            torch.randn(2, shape[1], generator=generator),
        )
        self.active = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        return out + x @ (self.slots[0] @ self.slots[1]).T if self.active else out


class Engine:
    """A text encoder with a prompt cache, a two-layer model and a RoPE table."""

    def __init__(self, seed: int) -> None:
        self.model = nn.ModuleDict(
            {"text": nn.Linear(4, 4), "first": nn.Linear(4, 4), "last": nn.Linear(4, 4)}
        )
        self.model.register_buffer("rope", torch.arange(4.0), persistent=False)
        self.cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self.update(weights(seed))

    def update(self, new: dict[str, torch.Tensor], skip: tuple[str, ...] = ()) -> None:
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if plain_name(name) not in skip:
                    p.copy_(new[plain_name(name)])

    @torch.no_grad()
    def generate(self) -> torch.Tensor:
        key = ("prompt", 1)
        if key not in self.cache:
            self.cache[key] = self.model["text"](torch.ones(1, 4))
        return self.model["last"](self.model["first"](self.cache[key] + self.model.rope))

    def snapshot(self, source: str = "rank0", **options) -> StateSnapshot:
        output = self.generate()
        roots = {"model": self.model, "prompt_cache": self.cache}
        return snapshot_state(roots, source=source, outputs={"latent": output}, **options)


def weights(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shapes = {"weight": (4, 4), "bias": (4,)}
    return {
        f"{layer}.{kind}": torch.randn(shape, generator=generator)
        for layer in ("text", "first", "last")
        for kind, shape in shapes.items()
    }


def kinds(report) -> dict[RefitFindingKind, tuple[str, ...]]:
    return {f.kind: f.names for f in report.findings}


# --- healthy engines ------------------------------------------------------------------------------


def test_two_cold_starts_and_a_clean_update_pass():
    engine = Engine(1)  # no request before the update: nothing is cached yet
    engine.update(weights(2))
    for updated in (Engine(2), engine):
        report = compare_states([updated.snapshot()], [Engine(2).snapshot()])
        assert report.ok and report.notes == ()
        assert report.tensors_compared == 8  # six parameters, the RoPE table, one cache entry
        assert report.outputs_compared == 1
        assert report.flags_compared == 10  # training, in_features and out_features; the model's


def test_the_check_changes_nothing():
    engine = Engine(1)
    before = {k: v.clone() for k, v in engine.model.state_dict().items()}
    engine.snapshot(count_uncovered=True)
    assert all(torch.equal(v, before[k]) for k, v in engine.model.state_dict().items())


# --- the four planted faults ----------------------------------------------------------------------


def test_stale_prompt_cache():
    engine = Engine(1)
    old = engine.snapshot()
    engine.update(weights(2))
    report = compare_states([engine.snapshot()], [Engine(2).snapshot()], before=[old])
    assert kinds(report) == {OUTPUT: ("latent",), CHANGED: ("prompt_cache.0",)}
    assert report.findings[1].stale == ("prompt_cache.0",)
    engine.cache.clear()
    assert compare_states([engine.snapshot()], [Engine(2).snapshot()]).ok


def test_lora_left_active_after_a_lora_request():
    engine, reference = Engine(2), Engine(2)
    engine.model["first"] = LoRALinear(engine.model["first"])
    names = kinds(compare_states([engine.snapshot()], [reference.snapshot()]))
    assert names[OUTPUT] == ("latent",)
    assert names[LEFTOVER] == ("model.first.slots.0", "model.first.slots.1")
    # The reference has served the same LoRA request and switched it off: only the flag is left.
    reference.model["first"] = LoRALinear(reference.model["first"])
    reference.model["first"].active = False
    report = compare_states([engine.snapshot()], [reference.snapshot()])
    assert kinds(report) == {OUTPUT: ("latent",), FLAG: ("model.first.active",)}
    assert "model.first.active is True, not False" in report.findings[1].message


def test_an_inactive_lora_slot_is_only_a_note():
    engine = Engine(2)
    engine.model["first"] = LoRALinear(engine.model["first"])
    engine.model["first"].active = False
    report = compare_states([engine.snapshot()], [Engine(2).snapshot()])
    assert report.ok
    assert [f.kind for f in report.notes] == [LEFTOVER, FLAG]


def test_a_parameter_that_kept_its_old_value():
    engine = Engine(1)
    old = engine.snapshot()
    engine.cache.clear()
    engine.update(weights(2), skip=("last.bias",))
    report = compare_states([engine.snapshot()], [Engine(2).snapshot()], before=[old])
    assert kinds(report) == {OUTPUT: ("latent",), CHANGED: ("model.last.bias",)}
    assert report.findings[1].stale == ("model.last.bias",)
    assert "1 kept the value from before the update" in report.findings[1].message


def test_one_rank_that_was_not_updated():
    failed = Engine(1)
    updated = [Engine(2).snapshot("rank0"), failed.snapshot("rank1")]
    reference = [Engine(2).snapshot("rank0"), Engine(2).snapshot("rank1")]
    report = compare_states(updated, reference, before=[failed.snapshot("rank1")])
    assert {f.source for f in report.findings} == {"rank1"}
    assert len(kinds(report)[CHANGED]) == 7
    assert set(report.findings[1].stale) == set(report.findings[1].names)


# --- what must not pass silently ------------------------------------------------------------------


def test_a_leftover_fails_without_an_output_to_clear_it():
    engine = Engine(2)
    engine.generate()
    engine.model["first"] = LoRALinear(engine.model["first"])
    reference = Engine(2)
    reference.generate()
    report = compare_states(
        [snapshot_state({"model": engine.model})], [snapshot_state({"model": reference.model})]
    )
    assert set(kinds(report)) == {LEFTOVER, FLAG} and report.outputs_compared == 0


def test_a_missing_rank_and_a_missing_tensor_fail():
    both = [Engine(2).snapshot("rank0"), Engine(2).snapshot("rank1")]
    assert kinds(compare_states(both[:1], both)) == {SOURCE: ("rank1",)}
    assert kinds(compare_states(both, both[:1])) == {SOURCE: ("rank1",)}
    engine = Engine(2)
    snapshot = engine.snapshot()
    del engine.model["last"]
    smaller = snapshot_state({"model": engine.model, "prompt_cache": engine.cache})
    names = kinds(compare_states([smaller], [snapshot]))
    assert names[MISSING] == ("model.last.weight", "model.last.bias")
    assert names[OUTPUT] == ("latent",)


def test_empty_and_ambiguous_input_raises():
    snapshot = Engine(2).snapshot()
    with pytest.raises(ValueError, match="nothing was recorded"):
        compare_states([StateSnapshot("rank0")], [snapshot])
    with pytest.raises(ValueError, match="two snapshots"):
        compare_states([snapshot, snapshot], [snapshot])
    with pytest.raises(ValueError, match="two tensors are named"):
        snapshot_state({"a": [torch.ones(1), torch.ones(1)]}, rename=lambda name: "x")


# --- records --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tensor",
    [
        torch.tensor(1.5),
        torch.empty(0, 3),
        torch.arange(6).reshape(2, 3).T,
        torch.ones(3, dtype=torch.bfloat16),
        torch.ones(2, dtype=torch.complex64).conj(),
        torch.tensor([True, False]),
    ],
)
def test_records_of_unusual_tensors(tensor):
    record = tensor_record(tensor)
    assert record == tensor_record(tensor.clone())
    assert record.shape == tuple(tensor.shape)
    assert record.nbytes == tensor.numel() * tensor.element_size()


def test_records_differ_in_every_respect_that_matters():
    zero = torch.zeros(4)
    others = [zero.clone().index_fill_(0, torch.tensor([3]), -0.0), zero.view(2, 2), zero.int()]
    others.append(torch.zeros(4, device="meta"))
    assert len({tensor_record(t).digest for t in [zero, *others]}) == 5


def test_nested_state_buffers_and_plain_attributes_are_found():
    model = nn.Module()
    model.register_buffer("table", torch.ones(2), persistent=False)
    model.kept = {"a": [torch.ones(1), (torch.ones(1),)], ("key", 1): torch.ones(1), "n": 3}
    snapshot = snapshot_state({"m": model})
    assert set(snapshot.tensors) == {"m.table", "m.kept.a.0", "m.kept.a.1.0", "m.kept.1"}


def test_flags_are_plain_values_only():
    model = nn.Module()
    model.on, model.scale, model.mask, model.slot = True, {"a": 0.5}, (True, None), None
    model.path, model.names, model.other = "/some/path", ["a"], object()
    model.mixed, model.long = [1, torch.ones(1)], list(range(100))
    model.register_parameter("bias", None)
    flags = snapshot_state({"m": model, "active": 3}).flags
    assert len(flags.pop("m.long")) == 64  # a digest
    assert flags == {
        "m.training": "True",
        "m.on": "True",
        "m.scale": "{'a': 0.5}",
        "m.mask": "(True, None)",
        "m.slot": "None",
        "m.mixed.0": "1",
        "active": "3",
    }


def test_uncovered_tensors_are_counted():
    model = nn.Linear(4, 4)
    first = snapshot_state({"m": model}, count_uncovered=True)
    hidden = [torch.ones(1000)]
    second = snapshot_state({"m": model}, count_uncovered=True)
    assert second.uncovered_tensors == first.uncovered_tensors + 1
    assert second.uncovered_bytes - first.uncovered_bytes == hidden[0].nbytes
    assert snapshot_state({"m": model}).uncovered_bytes is None


def test_snapshots_and_reports_survive_json():
    engine = Engine(1)
    engine.generate()
    engine.update(weights(2))
    snapshot = engine.snapshot()
    loaded = StateSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))
    assert loaded == snapshot
    report = compare_states([loaded], [Engine(2).snapshot()])
    data = json.loads(json.dumps(report.to_dict()))
    assert data["ok"] is False
    assert [f["kind"] for f in data["findings"]] == ["output_changed", "tensor_changed"]
    assert report.metrics()["refit_state/tensor_changed"] == 1.0
    with pytest.raises(ValueError, match="refit-state-check/v1"):
        StateSnapshot.from_dict({**snapshot.to_dict(), "schema_version": "other"})


def test_tensors_without_data_are_not_compared():
    def snap(device, outputs=None):
        return snapshot_state({"model": nn.Linear(4, 4, device=device)}, outputs=outputs)

    report = compare_states([snap("meta")], [snap("meta")])
    assert not report.ok and (report.tensors_compared, report.bytes_compared) == (0, 0)
    assert list(kinds(report)) == [RefitFindingKind.TENSOR_WITHOUT_DATA]
    # Equal outputs show that the engines do not need them.
    out = {"image": torch.ones(2)}
    report = compare_states([snap("meta", out)], [snap("meta", out)])
    assert report.ok and [n.kind for n in report.notes] == [RefitFindingKind.TENSOR_WITHOUT_DATA]


def test_wrappers_are_removed_below_the_root_and_the_root_keeps_its_name():
    class Wrapper(nn.Module):  # what DDP does to the names
        def __init__(self, module):
            super().__init__()
            self.module = module

    torch.manual_seed(0)
    model = nn.Linear(2, 2)
    plain, wrapped = (snapshot_state({"model": m}).tensors for m in (model, Wrapper(model)))
    assert plain == wrapped and set(plain) == {"model.weight", "model.bias"}
    names = snapshot_state({"module": model, "weight": torch.ones(1)}).tensors
    assert set(names) == {"module.weight", "module.bias", "weight"}
