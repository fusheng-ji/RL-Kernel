# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Recorded FP8 scales across a denoising trajectory (N3), on the CPU.

The property under test is one sentence: a quantized recompute of a sample reproduces the
quantized rollout of that sample bitwise, whatever batch it runs in, as long as it reads
the rollout's scales. Three things have to hold for that to mean anything:

* the record is faithful — the sidecar round-trips, and a damaged or mismatched one is
  refused rather than used;
* it is sufficient — a replay in different company, with different neighbours, reproduces
  the trajectory under the per-tensor recipe, which without the record it cannot;
* it is necessary where it claims to be — the controls (a wrong scale, no record at all)
  show up in the trajectory comparison instead of passing quietly.

The honest part of the result is that under the kernel's own per-token-group recipe the
recompute matches even without a record: group scales are row-local, so there was nothing
for the batch to change. The record is what makes that true of a recipe that is not.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from rl_engine.contracts.trajectory import schema
from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import Fp8DitLinearOp, per_tensor_scales
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.quant_linear import QuantizedLinear, swap_linears
from rl_engine.validation.trajectory.quant_record import (
    Layout,
    QuantScaleStore,
    pack_ue8m0,
    unpack_ue8m0,
)
from rl_engine.validation.trajectory.synthetic_quant import SyntheticQuantFlow

STEPS = 3
PROFILE = rp.build_profile("fp8-dit-synthetic", strict=True)


def _rollout(**kwargs: Any) -> tuple[QuantScaleStore, dict, dict]:
    store = QuantScaleStore(mode="record")
    flow = SyntheticQuantFlow(num_steps=STEPS, store=store, **kwargs)
    artifact, tensors = rp.capture(flow, PROFILE, num_steps=STEPS, label="rollout")
    return store, artifact, tensors


def _recompute(
    rollout: tuple[QuantScaleStore, dict, dict],
    *,
    mode: str,
    scheme: str = "group",
    **kwargs: Any,
) -> tuple[dict, QuantScaleStore]:
    store, artifact, tensors = rollout
    replay_store = QuantScaleStore(mode=mode)
    if mode == "replay":
        replay_store.scales = {key: value.clone() for key, value in store.scales.items()}
    flow = SyntheticQuantFlow(num_steps=STEPS, store=replay_store, scheme=scheme, **kwargs)
    report, _, _ = rp.replay(flow, artifact, tensors, mode="forced", profile=PROFILE)
    return report, replay_store


class TestLayout:
    """Which rows of one call belong to the sample the trajectory follows."""

    def test_the_sample_is_its_block_of_the_full_request(self):
        assert Layout(batch=2, rows=3160, sample=1).slice(6320) == slice(3160, 6320)

    def test_a_module_that_sees_fewer_rows_is_split_the_same_way(self):
        # the H3 text token refiner runs on the text rows of each sample, not on all of them
        assert Layout(batch=2, rows=3160, sample=1).slice(240) == slice(120, 240)
        assert Layout(batch=2, rows=3160, sample=0).slice(240) == slice(0, 120)

    def test_rows_that_do_not_divide_into_samples_are_refused(self):
        with pytest.raises(ValueError, match="equal samples"):
            Layout(batch=2, rows=3160, sample=1).slice(241)

    def test_a_sample_outside_the_batch_is_refused(self):
        with pytest.raises(ValueError, match="outside batch"):
            Layout(batch=2, rows=8, sample=2).slice(16)


class TestSidecar:
    def test_exponents_round_trip(self) -> None:
        scales = torch.tensor([[2.0**-10, 1.0], [2.0**20, 2.0**-126]])
        assert torch.equal(unpack_ue8m0(pack_ue8m0(scales)), scales)
        assert pack_ue8m0(scales).dtype == torch.uint8

    def test_a_scale_that_is_not_a_power_of_two_is_refused(self) -> None:
        with pytest.raises(ValueError):
            pack_ue8m0(torch.tensor([[0.3]]))
        with pytest.raises(ValueError):
            unpack_ue8m0(torch.zeros(1, 1, dtype=torch.uint8))

    def test_save_load_and_verify(self, tmp_path) -> None:
        store, _, _ = _rollout(batch=2, sample=1, neighbours="random")
        path = tmp_path / "scales.safetensors"
        metadata = store.save(path)
        assert metadata["bytes"] == sum(t.numel() for t in store.scales.values())
        loaded = QuantScaleStore.load(path, metadata)
        assert loaded.mode == "replay"
        for key, value in store.scales.items():
            assert torch.equal(loaded.scales[key], value)

    def test_a_damaged_sidecar_is_refused(self, tmp_path) -> None:
        store, _, _ = _rollout(batch=1, sample=0)
        path = tmp_path / "scales.safetensors"
        metadata = store.save(path)
        damaged = QuantScaleStore.load(path)
        key = next(iter(damaged.scales))
        damaged.scales[key] = damaged.scales[key] * 2.0
        with pytest.raises(ValueError, match="digest"):
            damaged.verify(metadata)
        short = QuantScaleStore.load(path)
        short.scales.pop(key)
        with pytest.raises(ValueError, match="does not match the metadata"):
            short.verify(metadata)

    def test_the_weights_of_a_replay_are_checked_against_the_rollout(self) -> None:
        store, _, _ = _rollout(batch=1, sample=0)
        metadata = store.metadata()
        name = next(iter(store.records.values())).module
        weight = torch.randn(2 * 128, 2 * 128, dtype=torch.bfloat16)
        op = Fp8DitLinearOp.from_dense(weight)
        with pytest.raises(ValueError, match="weight bytes differ"):
            store.check_weights(metadata, {name: (op.qw, op.sw)})

    def test_the_metadata_fits_a_sealed_artifact(self) -> None:
        store, artifact, _ = _rollout(batch=2, sample=0, neighbours="extreme")
        changed = dict(artifact)
        changed["metadata"] = {**artifact["metadata"], "quant": store.metadata()}
        schema.verify(schema.seal_dict(changed))


class TestRecompute:
    """Rollout versus recompute, through the trajectory contract."""

    def test_group_scales_match_without_a_record(self) -> None:
        """The honest baseline: row-local scales leave the batch nothing to change."""

        rollout = _rollout(batch=2, sample=1, neighbours="random")
        report, store = _recompute(rollout, mode="off", batch=3, sample=2, neighbours="extreme")
        assert report["verdict"] == "pass"
        assert store.replays == 0

    def test_the_record_is_used_and_the_recompute_matches(self) -> None:
        rollout = _rollout(batch=2, sample=1, neighbours="random")
        report, store = _recompute(rollout, mode="replay", batch=3, sample=2, neighbours="extreme")
        assert report["verdict"] == "pass"
        assert store.replays == STEPS * 4 and store.misses == []

    @pytest.mark.parametrize("neighbours", ["none", "random", "extreme"])
    def test_per_tensor_needs_the_record(self, neighbours: str) -> None:
        """The control recipe: the record decides whether the recompute reproduces."""

        rollout = _rollout(batch=2, sample=1, neighbours="random", scheme="per_tensor")
        with_record, _ = _recompute(
            rollout, mode="replay", scheme="per_tensor", batch=3, sample=2, neighbours=neighbours
        )
        assert with_record["verdict"] == "pass"
        without, _ = _recompute(
            rollout, mode="off", scheme="per_tensor", batch=3, sample=2, neighbours=neighbours
        )
        if neighbours == "extreme":
            assert without["verdict"] == "fail"
            assert without["first_divergence"]["step"] == 0
        else:  # a quieter batch may still agree; the point is that it is not guaranteed
            assert without["verdict"] in {"pass", "fail"}

    @pytest.mark.parametrize("factor", [2.0**4, 2.0**20])
    def test_an_altered_record_is_only_visible_once_it_clips(self, factor: float) -> None:
        """A UE8M0 scale is an exact rescaling: changing it moves no mantissa.

        So a record that is wrong by a power of two changes the quantized value only where
        the new scale saturates E4M3 or pushes the value under its subnormal floor. That
        is a property of the format, not a hole in the check, and it is why the control
        that matters is a *missing* record rather than a shifted one.
        """

        store, artifact, tensors = _rollout(batch=1, sample=0, scheme="per_tensor")
        altered = QuantScaleStore(mode="replay")
        altered.scales = {key: value.clone() for key, value in store.scales.items()}
        key = sorted(altered.scales)[0]
        altered.scales[key] *= factor
        flow = SyntheticQuantFlow(num_steps=STEPS, store=altered, scheme="per_tensor")
        report, _, _ = rp.replay(flow, artifact, tensors, mode="forced", profile=PROFILE)
        if factor >= 2.0**20:  # every value flushes to zero
            assert report["verdict"] == "fail"
            assert report["first_divergence"]["step"] == 0
        else:
            assert report["verdict"] in {"pass", "fail"}

    def test_a_missing_record_is_reported_not_guessed(self) -> None:
        rollout = _rollout(batch=1, sample=0)
        store, artifact, tensors = rollout
        partial = QuantScaleStore(mode="replay")
        partial.scales = {
            key: value.clone() for key, value in store.scales.items() if "block0" not in key
        }
        flow = SyntheticQuantFlow(num_steps=STEPS, store=partial)
        rp.replay(flow, artifact, tensors, mode="forced", profile=PROFILE)
        assert partial.misses and all("block0" in key for key in partial.misses)

    def test_a_record_of_the_wrong_shape_is_refused(self) -> None:
        store, _, _ = _rollout(batch=1, sample=0, tokens=6)
        wrong = QuantScaleStore(mode="replay")
        wrong.scales = {key: value[:1].clone() for key, value in store.scales.items()}
        flow = SyntheticQuantFlow(num_steps=STEPS, store=wrong, tokens=6)
        with pytest.raises(ValueError, match="recorded scales are"):
            rp.capture(flow, PROFILE, num_steps=STEPS, label="bad")

    def test_free_running_replay_also_matches(self) -> None:
        rollout = _rollout(batch=2, sample=0, neighbours="random", scheme="per_tensor")
        store, artifact, tensors = rollout
        replay_store = QuantScaleStore(mode="replay")
        replay_store.scales = {key: value.clone() for key, value in store.scales.items()}
        flow = SyntheticQuantFlow(
            num_steps=STEPS,
            store=replay_store,
            scheme="per_tensor",
            batch=4,
            sample=3,
            neighbours="extreme",
        )
        report, _, _ = rp.replay(flow, artifact, tensors, mode="free_running", profile=PROFILE)
        assert report["verdict"] == "pass"


class TestQuantizedLinearSurface:
    def test_the_store_records_once_per_step_and_module(self) -> None:
        store, _, _ = _rollout(batch=1, sample=0)
        assert len(store.records) == STEPS * 4
        assert sorted({record.module for record in store.records.values()}) == [
            "block0.ff",
            "block0.proj",
            "block1.ff",
            "block1.proj",
        ]

    def test_recording_the_same_module_twice_in_a_step_is_an_error(self) -> None:
        store = QuantScaleStore(mode="record").at_step(0)
        weight = torch.randn(128, 256, dtype=torch.bfloat16)
        linear = QuantizedLinear(Fp8DitLinearOp.from_dense(weight), "twice", store=store)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        linear(x)
        with pytest.raises(ValueError, match="recorded twice"):
            linear(x)

    def test_swap_linears_reports_what_it_skipped(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 128, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 100),  # not a multiple of the block
        ).to(torch.bfloat16)
        report = swap_linears(
            model,
            lambda name, module: True,
            build=lambda w: Fp8DitLinearOp.from_dense(w),
        )
        assert report.replaced == ["0"]
        assert "is not a multiple of 128" in report.skipped["2"]
        out = model(torch.randn(3, 256, dtype=torch.bfloat16))
        assert out.shape == (3, 100)

    def test_the_straight_through_gradients_come_from_the_op(self) -> None:
        weight = torch.randn(128, 256, dtype=torch.bfloat16)
        op = Fp8DitLinearOp.from_dense(weight)
        linear = QuantizedLinear(op, "grad", weight=weight.float(), mask_saturation=False)
        x = torch.randn(4, 256, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(4, 128, dtype=torch.bfloat16)
        linear(x).backward(dy)
        q, scales = op.quantize(x.detach())
        assert x.grad is not None and linear.weight is not None
        # ``x`` is BF16, so its gradient is the FP32 formula rounded once to BF16.
        assert x.grad.dtype == torch.bfloat16
        assert torch.equal(x.grad, op.backward_dx(dy).to(torch.bfloat16))
        assert linear.weight.grad is not None
        torch.testing.assert_close(
            linear.weight.grad, op.backward_dw(dy, q, scales), rtol=0, atol=0
        )

    def test_a_per_tensor_scale_function_moves_with_the_batch(self) -> None:
        weight = torch.randn(128, 256, dtype=torch.bfloat16)
        op = Fp8DitLinearOp.from_dense(weight)
        row = torch.randn(1, 256, dtype=torch.bfloat16)
        linear = QuantizedLinear(op, "pt", scale_fn=per_tensor_scales)
        alone = linear(row)
        crowded = linear(torch.cat([row, torch.full_like(row, 1e4)]))[:1]
        assert not torch.equal(alone, crowded)
