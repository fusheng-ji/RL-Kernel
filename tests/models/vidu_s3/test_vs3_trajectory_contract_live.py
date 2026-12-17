# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Live Vidu S3 Avatar-Mini adapter on the shared trajectory contract (CPU, tiny fixture)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.joint_attention import JointAttention
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels
from rl_engine.validation.models.vidu_s3_trajectory import EntryKey
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.adapters.vidu_s3_live import ViduS3MiniLiveAdapter

CHUNKS = 5


@pytest.fixture(scope="module")
def session():
    cfg = S.tiny_config("avatar-mini", 2)
    fx = S.random_fixture(cfg, seed=2)
    inputs = S.random_inputs(
        cfg, chunks=CHUNKS, seed=5, prompt_changes=(3,), reference_changes=(4,)
    )
    return cfg, fx, inputs


def _replay_kernels(cfg):
    return Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend="golden", self_replay=True
        )
    )


def _adapter(session, **kw):
    cfg, fx, inputs = session
    kw.setdefault("kernels", GOLDEN)
    return ViduS3MiniLiveAdapter(fx, inputs, model_identity={"name": "tiny"}, **kw)


def _profile(adapter):
    return rp.build_profile("vidu_s3_golden", strict=True, dispatch=adapter.declared_dispatch)


@pytest.fixture(scope="module")
def reference(session):
    a = _adapter(session)
    return rp.capture(a, _profile(a), num_steps=a.num_steps, label="reference")


def test_capture_equals_streaming_rollout_bitwise(session, reference):
    cfg, fx, inputs = session
    art, tensors = reference
    ro = S.rollout(fx, inputs, keep=True, record_layers=False)
    a = _adapter(session)
    assert a.num_steps == CHUNKS * 3 == art["num_steps"]
    for index in range(a.num_steps):
        chunk, step = a.chunk_step(index)
        for name in ("velocity", "latent"):
            want = ro.ledger.tensor(EntryKey(chunk, step, -1, "video", name))
            got = tensors[f"{index}.{name}.video"]
            assert want is not None and torch.equal(want.cpu(), got), (index, name)
        if step == a.evals:
            noise = ro.ledger.tensor(EntryKey(chunk, -1, -1, "noise", "chunk_noise"))
            assert noise is None or torch.equal(noise.cpu(), tensors[f"{index}.draw.video"])


@pytest.mark.parametrize("mode", ["forced", "free_running"])
def test_training_replay_matches_rollout(session, reference, mode):
    cfg, fx, inputs = session
    art, tensors = reference
    a = _adapter(session, mode="replay", train_fixture=fx.trainable(), kernels=_replay_kernels(cfg))
    report, _, _ = rp.replay(a, art, tensors, mode=mode, profile=_profile(a), label=mode)
    assert report["verdict"] == "pass", report["reasons"]
    assert a.rebuilds == 0


def test_forced_replay_rebuilds_from_a_foreign_history(session, reference):
    art, tensors = reference
    bad = dict(tensors)
    key = next(k for k in bad if k.endswith(".solver.committed.1"))
    bad[key] = bad[key].clone()
    bad[key].view(-1)[0] += 1
    a = _adapter(session)
    report, _, _ = rp.replay(a, art, bad, mode="forced", profile=_profile(a), label="bad")
    assert a.rebuilds > 0
    assert report["verdict"] == "fail"


def test_perturbation_is_caught_at_its_step(session, reference):
    art, tensors = reference
    a = _adapter(session, perturb_step=7)
    report, _, _ = rp.replay(a, art, tensors, mode="forced", profile=_profile(a), label="neg")
    assert report["verdict"] == "fail"
    assert report["first_divergence"]["step"] == 7
    assert report["first_divergence"]["boundary"] == "velocity"


def test_wrong_timesteps_and_seed_are_input_mismatches(session, reference):
    cfg, fx, inputs = session
    art, _ = reference
    ts = tuple(cfg.numerics.timesteps)
    a = _adapter(session, timesteps=(ts[0], ts[1], 0.8, ts[3]))
    other, _ = rp.capture(a, _profile(a), num_steps=a.num_steps, label="ts")
    assert any("solver" in r for r in cmp.compare(art, other)["reasons"])
    seeded = S.random_inputs(
        cfg, chunks=CHUNKS, seed=6, prompt_changes=(3,), reference_changes=(4,)
    )
    b = ViduS3MiniLiveAdapter(fx, seeded, GOLDEN, model_identity={"name": "tiny"})
    other, _ = rp.capture(b, _profile(b), num_steps=b.num_steps, label="seed")
    assert cmp.compare(art, other)["verdict"] == "fail"
