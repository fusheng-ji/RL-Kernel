# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared denoising-trajectory contract: sealing, strict/bounded comparison, replay and
injected integration faults on the CPU two-stream fixture."""

from __future__ import annotations

import copy
import json
import subprocess
import sys

import pytest
import torch

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.synthetic import DECLARED_DISPATCH, SyntheticAVFlow

STEPS = 8


def _profile(strict: bool = True) -> dict:
    return rp.build_profile("cpu_fp32_synthetic", strict=strict, dispatch=DECLARED_DISPATCH)


@pytest.fixture(scope="module")
def reference():
    return rp.capture(SyntheticAVFlow(num_steps=STEPS), _profile(), num_steps=STEPS)


# --- digest -------------------------------------------------------------------------------


def test_digest_distinguishes_signed_zero_dtype_and_shape():
    z = torch.zeros(4)
    assert dg.tensor_digest(z) != dg.tensor_digest(-z)
    assert dg.tensor_digest(z) != dg.tensor_digest(z.double())
    assert dg.tensor_digest(z) != dg.tensor_digest(z.reshape(2, 2))
    assert dg.tensor_digest(torch.arange(6.0).reshape(2, 3).t()) == dg.tensor_digest(
        torch.arange(6.0).reshape(2, 3).t().contiguous()
    )


def test_digest_matches_h3_convention():
    # rlkernel.h3.trajectory.v1: sha256("<dtype>|<shape>|" + raw bytes)
    import hashlib

    t = torch.tensor([1.0, -0.0, 2.5], dtype=torch.bfloat16)
    expected = hashlib.sha256(
        b"torch.bfloat16|(3,)|" + t.view(torch.uint8).numpy().tobytes()
    ).hexdigest()
    assert dg.tensor_digest(t) == expected


# --- sealing ------------------------------------------------------------------------------


def test_reference_is_sealed_and_reproducible(reference):
    artifact, tensors = reference
    schema.verify(artifact)
    again, _ = rp.capture(SyntheticAVFlow(num_steps=STEPS), _profile(), num_steps=STEPS)
    assert again["artifact_sha256"] == artifact["artifact_sha256"]
    assert schema.tensor_key(-1, "latent", "audio") in tensors


@pytest.mark.parametrize(
    "tamper",
    ["reorder_steps", "edit_digest", "truncate", "edit_sigma"],
)
def test_tampered_artifact_fails_closed(reference, tamper):
    artifact = copy.deepcopy(reference[0])
    records = artifact["step_records"]
    if tamper == "reorder_steps":
        records[1], records[2] = records[2], records[1]
    elif tamper == "edit_digest":
        records[3]["digests"]["latent"]["video"] = "0" * 64
    elif tamper == "truncate":
        records.pop()
    else:
        artifact["sigma_grids"]["video"][2] = dg.f32_hex(0.5)
    with pytest.raises(ValueError):
        schema.verify(artifact)
    report = cmp.compare(reference[0], artifact)
    assert report["verdict"] == "fail"
    assert "candidate artifact invalid" in report["reasons"][0]


def test_rng_free_trajectory_records_no_draws():
    artifact, _ = rp.capture(
        SyntheticAVFlow(num_steps=4, stochastic=False), _profile(), num_steps=4
    )
    assert artifact["rng"] == {"kind": "none"}
    assert all(not r["draws"] for r in artifact["step_records"])


# --- positive replays ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", rp.MODES)
def test_same_adapter_replays_bitwise(reference, mode):
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS), *reference, mode=mode, profile=_profile()
    )
    assert report["verdict"] == "pass", report["reasons"]
    assert report["class"] == "strict"
    assert report["summary"]["bitwise_equal"]
    json.dumps(report)  # machine-readable


def test_capture_vs_capture_pass(reference):
    cand, cand_t = rp.capture(SyntheticAVFlow(num_steps=STEPS), _profile(), num_steps=STEPS)
    report = cmp.compare(
        reference[0], cand, reference_tensors=reference[1], candidate_tensors=cand_t
    )
    assert report["verdict"] == "pass"


def test_fresh_process_capture_is_bitwise_equal(reference):
    code = (
        "import json,sys;"
        "from rl_engine.validation.trajectory import replay as rp;"
        "from rl_engine.validation.trajectory.synthetic import SyntheticAVFlow, DECLARED_DISPATCH;"
        f"a,_=rp.capture(SyntheticAVFlow(num_steps={STEPS}),"
        "rp.build_profile('cpu_fp32_synthetic',strict=True,dispatch=DECLARED_DISPATCH),"
        f"num_steps={STEPS});print(a['artifact_sha256'])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == reference[0]["artifact_sha256"]


def test_strict_tolerance_comes_from_ws1_registry(reference):
    spec = cmp.resolve_strict_tolerance("elementwise", "float32")
    assert (spec.mode, spec.atol, spec.rtol) == ("bitwise", 0.0, 0.0)
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS),
        *reference,
        mode="forced",
        profile=_profile(),
        tolerance=spec,
    )
    assert report["verdict"] == "pass"


# --- injected faults ----------------------------------------------------------------------

OUTPUT_FAULTS = [
    "step_order",
    "solver_history",
    "swap_av_positions",
    "missing_draw",
    "perturbed_op",
]


@pytest.mark.parametrize("fault", OUTPUT_FAULTS)
@pytest.mark.parametrize("mode", rp.MODES)
def test_output_faults_are_caught_in_replay(reference, fault, mode):
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS, fault=fault), *reference, mode=mode, profile=_profile()
    )
    assert report["verdict"] == "fail"
    assert report["first_divergence"] is not None


def test_forced_replay_isolates_the_faulty_step(reference):
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS, fault="perturbed_op", fault_step=5),
        *reference,
        mode="forced",
        profile=_profile(),
    )
    first = report["first_divergence"]
    assert (first["step"], first["boundary"], first["stream"]) == (5, "velocity", "video")
    # forced: later steps restart from the reference state, so only step 5 differs
    failing = {
        s["step"]
        for s in report["steps"]
        for b in s["boundaries"].values()
        for e in b.values()
        if not e["pass"]
    }
    assert failing == {5}


def test_free_running_shows_propagation(reference):
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS, fault="perturbed_op", fault_step=5),
        *reference,
        mode="free_running",
        profile=_profile(),
    )
    failing = {
        s["step"]
        for s in report["steps"]
        for b in s["boundaries"].values()
        for e in b.values()
        if not e["pass"]
    }
    assert failing == set(range(5, STEPS))
    assert not report["summary"]["final_state_bitwise_equal"]
    # coupling carries the video error into audio
    assert report["steps"][6]["boundaries"]["latent"]["audio"]["max_abs"] > 0


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("sigma_grid", "sigma grids differ"),
        ("rng_draw", "random draws differ"),
        ("model_hash", "model identity differs"),
    ],
)
def test_input_faults_are_rejected_before_outputs(reference, fault, reason):
    cand, cand_t = rp.capture(
        SyntheticAVFlow(num_steps=STEPS, fault=fault), _profile(), num_steps=STEPS
    )
    report = cmp.compare(
        reference[0], cand, reference_tensors=reference[1], candidate_tensors=cand_t
    )
    assert report["verdict"] == "fail"
    assert any(reason in r for r in report["reasons"]), report["reasons"]
    assert report["steps"] == []


def test_hidden_fallback_fails_strict_profile(reference):
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS, fault="hidden_fallback"),
        *reference,
        mode="free_running",
        profile=_profile(),
    )
    assert report["verdict"] == "fail"
    assert report["first_divergence"] == {"step": 3, "boundary": "dispatch"}
    # outputs are identical: only the dispatch witness exposes the fallback
    assert report["summary"]["bitwise_equal"]


def test_different_tolerance_contract_is_not_comparable(reference):
    profile = _profile()
    profile["tolerance_contract_fingerprint"] = "f" * 64
    cand, _ = rp.capture(SyntheticAVFlow(num_steps=STEPS), profile, num_steps=STEPS)
    report = cmp.compare(reference[0], cand)
    assert "input mismatch: tolerance contract fingerprint differs" in report["reasons"]


# --- bounded class ------------------------------------------------------------------------


class _Spec:
    """Stand-in for a registry ToleranceSpec (bounded mode) in unit tests only."""

    def __init__(self, atol: float, rtol: float) -> None:
        self.mode, self.atol, self.rtol = "tolerance", atol, rtol

    def to_dict(self) -> dict:
        return {"mode": self.mode, "atol": self.atol, "rtol": self.rtol}


def test_bounded_class_accepts_small_and_rejects_large_error(reference):
    small, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS, fault="perturbed_op"),
        *reference,
        mode="forced",
        profile=_profile(),
        tolerance=_Spec(atol=1e-5, rtol=0.0),
    )
    assert small["class"] == "bounded"
    assert small["verdict"] == "pass", small["reasons"]
    assert not small["summary"]["bitwise_equal"]
    large, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS, fault="swap_av_positions"),
        *reference,
        mode="forced",
        profile=_profile(),
        tolerance=_Spec(atol=1e-5, rtol=0.0),
    )
    assert large["verdict"] == "fail"


def test_bounded_class_needs_tensors(reference):
    cand, _ = rp.capture(SyntheticAVFlow(num_steps=STEPS), _profile(), num_steps=STEPS)
    report = cmp.compare(reference[0], cand, tolerance=_Spec(1e-3, 0.0))
    assert report["verdict"] == "fail"
    assert "needs both sides' tensors" in report["reasons"][0]


def test_bfloat16_fixture_replays_bitwise():
    adapter = SyntheticAVFlow(num_steps=4, dtype=torch.bfloat16)
    ref = rp.capture(adapter, _profile(), num_steps=4)
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=4, dtype=torch.bfloat16),
        *ref,
        mode="free_running",
        profile=_profile(),
    )
    assert report["verdict"] == "pass"
