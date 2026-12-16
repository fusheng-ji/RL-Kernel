# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 rollout seams against the real SGLang of the run image (skipped without it).

The CPU seam tests use fakes; this file pins the SGLang API the seams read to the image's
classes: ``ForwardBatch`` (no ``req_to_token_pool``: the request table comes from the forward
context's attention backend), ``LoRABatchInfo`` / ``MoELoRABatchInfo`` fields,
``forward_with_base``'s signature, and ``FusedMoEWithLoRA.forward`` routing to the strict MoE.
"""

from __future__ import annotations

import dataclasses
import inspect
import types

import pytest
import torch

fbi = pytest.importorskip("sglang.srt.model_executor.forward_batch_info")
fc = pytest.importorskip("sglang.srt.model_executor.forward_context")

from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams  # noqa: E402


def _real_batch(mode, lens, slots):
    fb = fbi.ForwardBatch.__new__(fbi.ForwardBatch)
    fb.forward_mode = mode
    fb.extend_seq_lens_cpu = lens
    fb.req_pool_indices = torch.tensor(slots)
    return fb


def test_forward_batch_fields_the_mla_seam_reads():
    fields = {f.name for f in dataclasses.fields(fbi.ForwardBatch)}
    for name in ("forward_mode", "extend_seq_lens_cpu", "req_pool_indices"):
        assert name in fields, name
    assert hasattr(fc, "get_req_to_token_pool") and hasattr(fc, "has_forward_context")


def test_req_to_token_from_forward_context_with_real_forward_batch():
    table = torch.arange(12, dtype=torch.int32).view(3, 4)
    backend = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=table))
    fb = _real_batch(fbi.ForwardMode.EXTEND, [3, 2], [2, 0])
    assert not hasattr(fb, "req_to_token_pool")  # the 13L v4 crash: read from the batch
    with fc.forward_context(fc.ForwardContext(attn_backend=backend)):
        assert full_seams._req_to_token(fb) is table
    assert full_seams._token_requests(fb, 5) == [(0, 0, 3), (1, 3, 2)]
    dec = _real_batch(fbi.ForwardMode.DECODE, None, [1, 2])
    assert full_seams._token_requests(dec, 2) == [(0, 0, 1), (1, 1, 1)]


def test_lora_batch_info_fields():
    utils = pytest.importorskip("sglang.srt.lora.utils")
    fields = {f.name for f in dataclasses.fields(utils.LoRABatchInfo)}
    for name in ("num_segments", "seg_indptr", "weight_indices", "lora_ranks", "scalings",
                 "permutation", "moe_lora_info"):  # fmt: skip
        assert name in fields, name
    assert "token_lora_mapping" in {f.name for f in dataclasses.fields(utils.MoELoRABatchInfo)}


def test_forward_with_base_signature():
    base = pytest.importorskip("sglang.srt.lora.backend.base_backend")
    params = list(inspect.signature(base.BaseLoRABackend.forward_with_base).parameters)
    assert params[:8] == ["self", "layer", "x", "base_fn", "lora_a", "lora_b",
                          "output_offset", "offsets"]  # fmt: skip
    for kw in ("all_reduce", "kind", "pruned_batch_info"):
        assert kw in params, kw


def test_fused_moe_lora_wrapper_routes_to_strict_experts(monkeypatch):
    layers = pytest.importorskip("sglang.srt.lora.layers")
    cls = layers.FusedMoEWithLoRA
    native = cls.forward
    monkeypatch.setattr(cls, "forward", native)  # restore the class after the test
    full_seams._install_moe_lora_wrapper()
    seen = {}

    def fake_strict(moe, experts, native_fwd):
        def fwd(hidden_states, topk_output, **kwargs):
            seen.update(moe=moe, experts=experts)
            return "strict"

        return fwd

    monkeypatch.setattr(full_seams, "_moe_experts_forward", fake_strict)
    monkeypatch.setattr(full_seams, "_on", lambda seam: True)
    wrapper = cls.__new__(cls)
    torch.nn.Module.__init__(wrapper)
    owner = object()
    wrapper.base_layer = types.SimpleNamespace(_rlk_moe_owner=owner)
    assert wrapper.forward(torch.zeros(1), None) == "strict"
    assert seen == {"moe": owner, "experts": wrapper}
