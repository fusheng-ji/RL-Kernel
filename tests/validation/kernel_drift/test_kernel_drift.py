# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import dataclasses
import json
import threading

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.validation.kernel_drift import KernelDriftError, KernelDriftGuard, Probe, TensorSpec
from rl_engine.validation.kernel_drift import probes as probes_module
from rl_engine.validation.kernel_drift import record_probes
from rl_engine.validation.kernel_drift.probes import tensor_digest


class TinyDecoder(nn.Module):
    """A convolution, a GroupNorm and an attention, as in a video VAE."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(4, 8, 3, padding=1)
        self.norm = nn.GroupNorm(2, 8)
        self.out = nn.Conv3d(8, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.conv(x)) + self.norm(self.conv(x))
        tokens = x.flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
        x = F.scaled_dot_product_attention(tokens, tokens, tokens).squeeze(1).mT.view_as(x)
        return self.out(x)


@pytest.fixture
def job():
    torch.manual_seed(0)
    model, x = TinyDecoder(), torch.randn(1, 4, 2, 6, 6)
    return lambda: model(x)


class Switch:
    """Stands for an operator whose kernel can change: one output bit flips when ``on``."""

    def __init__(self, op) -> None:
        self.op, self.on = op, False

    def __call__(self, *args, **kwargs):
        out = self.op(*args, **kwargs).clone()
        if self.on:
            out.view(torch.int32).view(-1)[-1] ^= 1
        return out


def guard_with_switch(job):
    probes = list(record_probes(job))
    index = next(i for i, p in enumerate(probes) if p.kind == "conv")
    switch = Switch(probes[index].op)
    probes[index] = dataclasses.replace(probes[index], op=switch)
    return KernelDriftGuard(probes), switch, probes[index].name


def test_records_each_distinct_call_once(job):
    kinds = [p.kind for p in record_probes(job)]
    assert kinds.count("conv") == 2  # the repeated 3x3x3 convolution is one probe
    assert kinds.count("group_norm") == 1
    assert kinds.count("attention") == 1


def test_records_what_selects_the_kernel():
    x, w = torch.randn(1, 4, 2, 6, 6), torch.randn(8, 4, 1, 3, 3)
    last = x.contiguous(memory_format=torch.channels_last_3d)
    before = torch.backends.cudnn.deterministic

    def calls():
        F.conv3d(x, w)
        F.conv3d(last, w)
        F.conv3d(x, w, padding=1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            F.conv3d(x, w)
        torch.backends.cudnn.deterministic = not before
        F.conv3d(x, w)

    try:
        probes = record_probes(calls)
    finally:
        torch.backends.cudnn.deterministic = before
    assert len(probes) == 5  # layout, padding, autocast dtype and cuDNN flags all count
    assert probes[1].args[0].stride == last.stride()
    assert probes[3].args[0].dtype == torch.bfloat16
    assert KernelDriftGuard(probes).check("clean").drifted == ()
    assert torch.backends.cudnn.deterministic == before


def test_clean_process_raises_no_alarm_and_leaves_the_job_alone(job):
    expected, state = job(), torch.get_rng_state()
    guard = KernelDriftGuard.record(job)
    for i in range(20):
        report = guard.check(f"check {i}")
        assert report.complete and not report.drifted
        report.raise_if_drifted()
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(job(), expected)


def test_one_changed_bit_is_reported_and_so_is_the_way_back(job):
    guard, switch, name = guard_with_switch(job)
    guard.check("before").raise_if_drifted()
    switch.on = True
    report = guard.check("after squeeze")
    assert [d.probe for d in report.drifted] == [name]
    assert report.metrics()["kernel_drift/drifted"] == 1.0
    assert json.loads(json.dumps(report.to_dict()))["drifted"][0]["probe"] == name
    with pytest.raises(KernelDriftError, match="after squeeze: 1 of 4 operators"):
        report.raise_if_drifted()
    switch.on = False
    guard.check("restored").raise_if_drifted()


def test_another_thread_is_refused(job):
    guard, caught = KernelDriftGuard.record(job), []

    def run():
        try:
            guard.check("elsewhere")
        except RuntimeError as error:
            caught.append(str(error))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert len(caught) == 1 and "per thread" in caught[0]


def test_probe_short_of_memory_does_not_run(job, monkeypatch):
    guard, switch, name = guard_with_switch(job)
    guard._baseline[name] = dataclasses.replace(guard._baseline[name], needed_bytes=1000)
    switch.on = True
    monkeypatch.setattr(guard, "_free_bytes", lambda: guard.memory_margin_bytes + 999.0)
    report = guard.check("squeezed")
    assert report.skipped == (name,) and not report.complete
    assert report.drifted == () and report.checked == 3
    monkeypatch.setattr(guard, "_free_bytes", lambda: guard.memory_margin_bytes + 1000.0)
    assert [d.probe for d in guard.check("freed").drifted] == [name]


def test_unreproducible_probe_is_left_out(job):
    probes = list(record_probes(job))
    noisy = dataclasses.replace(probes[0], op=lambda *a, **k: torch.rand(4))
    guard = KernelDriftGuard([noisy, *probes[1:]])
    report = guard.check("noisy")
    assert report.unstable == (noisy.name,)
    assert report.checked == len(probes) - 1 and not report.drifted


def test_no_operator_to_follow():
    with pytest.raises(ValueError, match="no probes"):
        KernelDriftGuard.record(lambda: torch.ones(2) + 1)


def test_digests_agree_between_guards(job):
    assert KernelDriftGuard.record(job).digests == KernelDriftGuard.record(job).digests


def test_attention_arguments():
    q = torch.randn(1, 2, 5, 8)
    mask = torch.zeros(1, 1, 5, 5).expand(1, 2, 5, 5)

    def calls():
        F.scaled_dot_product_attention(q, q, q, dropout_p=0.5)
        F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        F.scaled_dot_product_attention(q, q, q, attn_mask=torch.ones(5, 5, dtype=torch.bool))

    guard = KernelDriftGuard.record(calls, memory_margin_bytes=0)
    report = guard.check("attention")
    assert report.unstable == () and report.drifted == ()
    assert report.checked == len(record_probes(calls))


def test_spec_keeps_layout_and_overlap():
    base = torch.randn(3, 1, 4)
    for tensor in (base, base.transpose(0, 2), base.expand(3, 5, 4), torch.ones(2, 3).bool()):
        spec = TensorSpec.of(tensor)
        filled = spec.fill(0)
        assert TensorSpec.of(filled) == spec
        assert torch.equal(filled, spec.fill(0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_digest_sees_every_bit(dtype, monkeypatch):
    monkeypatch.setattr(probes_module, "_HASH_CHUNK", 7)
    x = torch.randn(2, 3, 2, 4, 2, dtype=dtype)
    reference = tensor_digest(x)
    assert tensor_digest(x.contiguous(memory_format=torch.channels_last_3d)) == reference
    assert tensor_digest(x.view(3, 2, 2, 4, 2)) != reference
    integer = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    for index in range(0, x.numel(), 5):
        for bit in (0, 8 * x.element_size() - 2):
            changed = x.clone()
            changed.view(integer).view(-1)[index] ^= 1 << bit
            assert tensor_digest(changed) != reference
    swapped = x.clone().view(-1)
    swapped[[0, 9]] = swapped[[9, 0]]
    assert tensor_digest(swapped.view_as(x)) != reference
    assert tensor_digest(torch.zeros(3, dtype=dtype)) != tensor_digest(-torch.zeros(3, dtype=dtype))


def test_digest_does_not_depend_on_the_chunk(monkeypatch):
    x = torch.randn(101)
    reference = tensor_digest(x)
    monkeypatch.setattr(probes_module, "_HASH_CHUNK", 10)
    assert tensor_digest(x) == reference


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and cuDNN")
def test_real_cudnn_plan_replaced_by_one_starved_call():
    """pytorch/pytorch#209252 on real hardware. A fixed PyTorch skips."""

    x = torch.randn(1, 192, 4, 122, 210, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 192, 3, 3, 3, device="cuda", dtype=torch.bfloat16)
    reference = F.conv3d(x, w)
    guard = KernelDriftGuard.record(lambda: F.conv3d(x, w), memory_margin_bytes=0)
    guard.check("before").raise_if_drifted()
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    budget = torch.cuda.memory_reserved() + reference.nbytes + (8 << 20)
    torch.cuda.set_per_process_memory_fraction(budget / total)
    try:
        assert guard.check("starved").skipped  # the guard must not cause the switch itself
        F.conv3d(x, w)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    if torch.equal(F.conv3d(x, w), reference):
        pytest.skip("this PyTorch or GPU keeps the plan")
    with pytest.raises(KernelDriftError):
        guard.check("after").raise_if_drifted()


def test_probe_is_public():
    assert {f.name for f in dataclasses.fields(Probe)} >= {"name", "kind", "op", "args"}


def test_a_guard_without_a_reproducible_probe_is_refused(job):
    noisy = dataclasses.replace(next(iter(record_probes(job))), op=lambda *a, **k: torch.rand(4))
    with pytest.raises(ValueError, match="no probe repeats"):
        KernelDriftGuard([noisy])
