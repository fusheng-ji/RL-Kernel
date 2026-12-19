# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPS sampler of the live H3 trajectory adapter on CPU, with a stand-in for the transformer:
the exported correction fields, their sign convention and the consistency tiers built on them."""

from __future__ import annotations

import contextlib

import pytest
import torch

from rl_engine.contracts.trajectory import schema, tiers, verify_tier
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.adapters.h3_live import BATCH, H3LiveAdapter, h3_sigma_grids

STEPS = 5


class _Model:
    """Velocity of a batch whose rows do not interact; ``drift`` scales every output."""

    def __init__(self, drift: float = 1.0) -> None:
        self.drift = drift

    def __call__(self, hidden_states, audio_hidden_states, timestep, **_):
        video = torch.tanh(hidden_states.float() + timestep[1]) * self.drift
        audio = torch.tanh(audio_hidden_states.float() + timestep[2]) * self.drift
        return video, audio


@pytest.fixture(autouse=True)
def _no_transformer(monkeypatch):
    from rl_engine.validation.models import h3_full_model as fm

    monkeypatch.setattr(fm, "full_model_execution", lambda *a, **k: contextlib.nullcontext())


def _adapter(drift: float = 1.0, **kw) -> H3LiveAdapter:
    gen = torch.Generator().manual_seed(0)
    noise = {"video": torch.randn(1, 4, 6, generator=gen)}
    noise["audio"] = torch.randn(1, 3, 2, generator=gen)
    base = {
        "encoder_hidden_states": torch.zeros(1, 2, 4),
        "token_tags": torch.tensor([1, 1, 0, 0, 0, 0, 2, 2, 2]),
        "timestep_indices": torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1]),
    }
    return H3LiveAdapter(
        _Model(drift),
        base,
        noise,
        model_identity={"name": "stand-in"},
        sigma_grids=h3_sigma_grids(STEPS, {"video": 12.0, "audio": 3.0}),
        noise_seed=7,
        **{"sampler": "cps", **kw},
    )


def _profile(tier: str, layout: str = "single") -> dict:
    conditions = {
        "arch": ["cpu"],
        "precision": ["bfloat16"],
        "batch": ["single", "row1_of_2"],
        "parallel": ["none"],
    }
    claim = tiers.declare({s: {"tier": tier} for s in ("video", "audio")}, conditions)
    ran = _adapter(layout=layout).run_conditions()
    return rp.build_profile(
        "stand_in",
        dispatch={"execution": "provider"},
        extra={tiers.PROFILE_KEY: claim, tiers.RUN_CONDITIONS_KEY: ran},
    )


def test_cps_step_exports_the_correction_fields():
    adapter = _adapter()
    artifact, t = rp.capture(adapter, _profile("corrected"), num_steps=STEPS)
    schema.verify(artifact)
    assert artifact["rng"] == {"kind": "materialized"}
    for s in adapter.streams:
        for k in range(STEPS):
            mean = t[schema.tensor_key(k, tiers.PREV_SAMPLE_MEAN, s)]
            std = t[schema.tensor_key(k, tiers.NOISE_STD_DEV, s)]
            noise = t[schema.draw_key(k, s)]
            assert torch.equal(mean + std * noise, t[schema.tensor_key(k, "latent", s)])
        # the H3 velocity points to the data: the last step lands on x0 = x + sigma * v
        last = STEPS - 1
        x = t[schema.tensor_key(last - 1, "latent", s)]
        v = t[schema.tensor_key(last, "velocity", s)]
        x0 = x + adapter.sigma_grids()[s][last] * v
        torch.testing.assert_close(t[schema.tensor_key(last, "latent", s)], x0)
        assert float(t[schema.tensor_key(last, tiers.NOISE_STD_DEV, s)]) == 0.0


@pytest.mark.parametrize(
    ("tier", "drift", "layout", "verdict", "reached"),
    [
        ("bitwise", 1.0, "batched", "pass", "bitwise"),
        ("corrected", 1.1, "single", "pass", "corrected"),
        ("bitwise", 1.1, "single", "fail", "corrected"),
    ],
)
def test_cps_replay_meets_or_breaks_its_claim(tier, drift, layout, verdict, reached):
    ref, ref_t = rp.capture(_adapter(), _profile(tier), num_steps=STEPS)
    profile = _profile(tier, layout)
    _, cand, cand_t = rp.replay(
        _adapter(drift, layout=layout), ref, ref_t, mode="forced", profile=profile
    )
    report = verify_tier(ref, cand, reference_tensors=ref_t, candidate_tensors=cand_t)
    assert (report["verdict"], report["reached"]) == (verdict, reached), report["reasons"]
    assert cand["profile"]["run_conditions"]["batch"] == BATCH[layout]
    assert report["streams"]["video"]["noise_std_zero_steps"] == [STEPS - 1]


def test_ode_steps_follow_the_data_ward_velocity():
    """Each step is the provider scheduler's ``x' = r x + (1 - r) x0`` with ``r = s' / s`` and
    ``x0 = x + s v``, and the last one lands on ``x0``."""

    ode = _adapter(sampler="euler_ode")
    assert (ode.boundaries, ode.rng_kind, ode.draw(0)) == (("velocity", "latent"), "none", {})
    artifact, t = rp.capture(ode, {"profile_id": "stand_in"}, num_steps=STEPS)
    assert artifact["solver"]["velocity"] == "data_ward"
    for s, grid in ode.sigma_grids().items():
        for k in range(STEPS):
            x, v = (t[schema.tensor_key(*key, s)] for key in ((k - 1, "latent"), (k, "velocity")))
            x0, r = x + grid[k] * v, grid[k + 1] / grid[k]
            expected = r * x + (1 - r) * x0
            torch.testing.assert_close(t[schema.tensor_key(k, "latent", s)], expected)
        torch.testing.assert_close(t[schema.tensor_key(STEPS - 1, "latent", s)], x0)


def test_declared_h3_bounds_are_a_valid_claim_calibrated_on_other_seeds():
    import json
    from pathlib import Path

    from tools.validation.models import h3_consistency_tiers as tool

    path = Path(tool.__file__).with_name("h3_consistency_bounds.json")
    declared = json.loads(path.read_text())
    claim = declared["claim"]
    assert tiers.claim_sha256(claim) == declared["claim_sha256"]
    tiers.validate_claim(
        claim,
        streams=("video", "audio"),
        boundaries=_adapter().boundaries,
        rng_kind="materialized",
    )
    assert not set(declared["calibration"]["seeds"]) & set(tool.REPORT_SEEDS)
    for stream, worst in declared["calibration"]["largest"].items():
        for boundary, metric in tool.BOUNDED_METRIC.items():
            bound = claim["streams"][stream]["bounds"][boundary][metric]
            assert bound == tool._round_up(tool.SAFETY * worst[boundary])
