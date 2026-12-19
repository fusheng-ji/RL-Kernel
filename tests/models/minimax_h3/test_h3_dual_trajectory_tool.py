# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Timestep and step direction of the dual-trajectory sampler, on CPU with a stand-in model."""

from __future__ import annotations

import contextlib
import copy

import pytest
import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.models.minimax_h3 import trajectory as tj
from tools.validation.models import h3_dual_trajectory as tool

TARGET = {"video": 0.5, "audio": -0.25}


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(tool, "full_model_execution", lambda *a, **k: contextlib.nullcontext())

    def sample(layout: str = "single"):
        seen = []

        def model(hidden_states, audio_hidden_states, timestep, **_):
            seen.append(timestep.tolist())
            sigma = 1.0 - timestep[1]  # H3: t = 1 - sigma, and x0 = x + sigma * v
            return tuple(
                (TARGET[name] - x.float()) / sigma
                for name, x in (("video", hidden_states), ("audio", audio_hidden_states))
            )

        gen = torch.Generator().manual_seed(0)
        noise = {"video": torch.randn(1, 4, 6, generator=gen)}
        noise["audio"] = torch.randn(1, 3, 2, generator=gen)
        recorder = tool.sample(
            model,
            {"encoder_hidden_states": torch.zeros(1, 2, 4)},
            noise,
            candidate=False,
            strict_boundaries=False,
            layout=layout,
            label=layout,
            keep_tensors=True,
            seed=0,
        )
        return recorder, seen

    return sample


@pytest.mark.parametrize("layout", ["single", "batched"])
def test_sampler_reaches_the_data_the_model_predicts(run, layout):
    recorder, seen = run(layout)
    assert seen == [[0.0, 1.0 - sigma] for sigma in tool.SIGMAS[:-1]]
    for name, target in TARGET.items():
        start = recorder.tensors[f"0.latent.{name}"]
        final = recorder.tensors[f"{len(seen) - 1}.latent.{name}"]
        assert (start - target).abs().mean() > 0.1  # not already there after one step
        # the model reads BF16 latents, so x0 is met to BF16 precision
        torch.testing.assert_close(final, torch.full_like(final, target), atol=0.02, rtol=0)


def test_artifact_of_an_earlier_sampler_is_refused(run):
    recorder, _ = run()
    new = recorder.seal()
    old = copy.deepcopy(new)
    old["metadata"]["sampler"] = "euler-ode"
    del old["artifact_sha256"]
    old["artifact_sha256"] = dg.json_sha256(old)
    tj.verify(old)
    assert tj.input_mismatches(new, copy.deepcopy(new)) == []
    assert tj.input_mismatches(old, new) == ["sampler differs"]
    with pytest.raises(ValueError, match="sampler differs"):
        tj.drift_report(old, new)
