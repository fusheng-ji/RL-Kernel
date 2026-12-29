# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Consistency tiers of the shared trajectory contract: each tier passes where it holds, and
over-claimed, incomplete or edited claims are rejected at the right step and boundary."""

from __future__ import annotations

import copy
import json

import pytest
import torch

from rl_engine.contracts.trajectory import schema, tier_check, tiers, verify_tier
from rl_engine.validation.trajectory import replay as rp
from tests.contracts.synthetic_flow import DECLARED_DISPATCH, SyntheticAVFlow

STEPS = 6
BITWISE = {"tier": "bitwise"}
CORRECTED = {"tier": "corrected"}
CONDITIONS = {
    "arch": ["cpu"],
    "precision": ["float32"],
    "batch": ["single"],
    "parallel": ["none"],
}
RAN = {name: values[0] for name, values in CONDITIONS.items()}
MEAN, STD = tiers.PREV_SAMPLE_MEAN, tiers.NOISE_STD_DEV


def _bounded(limit: float = 1e-4, mean_over_std: float = 1e-3) -> dict:
    return {
        "tier": "bounded",
        "bounds": {
            "velocity": {"rel_l2": limit},
            MEAN: {tiers.MEAN_OVER_STD: mean_over_std},
            "latent": {"rel_l2": limit, "max_abs": limit},
        },
    }


def _claim(video: dict, audio: dict | None = None) -> dict:
    streams = {"video": video, "audio": video if audio is None else audio}
    return tiers.declare(streams, CONDITIONS)


def _profile(claim: dict | None, **ran: str) -> dict:
    extra: dict = {tiers.RUN_CONDITIONS_KEY: {**RAN, **ran}}
    if claim is not None:
        extra[tiers.PROFILE_KEY] = copy.deepcopy(claim)
    return rp.build_profile("cpu_fp32_synthetic", dispatch=DECLARED_DISPATCH, extra=extra)


def _adapter(fault: str = "none", **kw) -> SyntheticAVFlow:
    return SyntheticAVFlow(num_steps=STEPS, fault=fault, export_correction=True, **kw)


def _pair(claim: dict | None, fault: str = "none", mode: str = "forced", replay_claim=...):
    ref, ref_t = rp.capture(_adapter(), _profile(claim), num_steps=STEPS)
    profile = _profile(claim if replay_claim is ... else replay_claim)
    _, cand, cand_t = rp.replay(_adapter(fault), ref, ref_t, mode=mode, profile=profile)
    return ref, ref_t, cand, cand_t


def _verify(pair, **kw) -> dict:
    ref, ref_t, cand, cand_t = pair
    report = verify_tier(ref, cand, reference_tensors=ref_t, candidate_tensors=cand_t, **kw)
    json.dumps(report)  # machine-readable
    return report


def _at(where: dict) -> tuple:
    return where["step"], where["boundary"], where["stream"]


# --- each tier passes where it holds ------------------------------------------------------


@pytest.mark.parametrize("mode", rp.MODES)
@pytest.mark.parametrize("entry", [BITWISE, _bounded(), CORRECTED], ids=tiers.TIERS)
def test_identical_replay_meets_every_claim_and_reaches_bitwise(entry, mode):
    report = _verify(_pair(_claim(entry), mode=mode))
    assert report["verdict"] == "pass", report["reasons"]
    assert (report["claimed"], report["reached"]) == (entry["tier"], "bitwise")
    assert report["first_divergence"] is None


def test_bitwise_needs_no_tensors():
    ref, _, cand, _ = _pair(_claim(BITWISE))
    assert verify_tier(ref, cand)["verdict"] == "pass"


@pytest.mark.parametrize("mode", rp.MODES)
def test_small_error_meets_the_bounded_claim(mode):
    report = _verify(_pair(_claim(_bounded()), "perturbed_op", mode))
    assert report["verdict"] == "pass", report["reasons"]
    assert report["reached"] == "bounded"
    assert _at(report["first_divergence"]) == (3, "velocity", "video")
    assert report["first_violation"] is None


def test_unbounded_error_meets_the_corrected_claim_in_forced_replay_only():
    report = _verify(_pair(_claim(CORRECTED), "swap_av_positions"))
    assert report["verdict"] == "pass", report["reasons"]
    assert report["reached"] == "corrected"
    assert report["streams"]["audio"]["measured"][MEAN][tiers.MEAN_OVER_STD]["max"] > 0
    free = _verify(_pair(_claim(CORRECTED), "swap_av_positions", "free_running"))
    assert (free["verdict"], free["reached"]) == ("fail", None)
    assert "needs a forced replay" in free["reasons"][0]


def test_mean_over_std_is_the_per_sample_rms():
    ref, cand = torch.zeros(2, 3), torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 6.0]])
    one = tier_check._mean_over_std(ref, cand, torch.tensor([2.0]))
    assert one == pytest.approx((36 / 3) ** 0.5 / 2)  # the second sample is the largest
    # one std per sample; a sample with zero std has no density and gives 0
    assert tier_check._mean_over_std(ref, cand, torch.tensor([2.0, 0.0])) == pytest.approx(0.5)


# --- over-claims --------------------------------------------------------------------------


def test_over_claimed_bitwise_is_rejected_at_the_first_divergence():
    report = _verify(_pair(_claim(BITWISE), "perturbed_op"))
    assert report["verdict"] == "fail"
    assert (report["claimed"], report["reached"]) == ("bitwise", "corrected")
    assert _at(report["first_violation"]) == (3, "velocity", "video")
    assert "video claims bitwise but reaches corrected: step 3 velocity.video" in report["reasons"]


def test_over_claimed_bound_is_rejected_and_names_the_metric():
    report = _verify(_pair(_claim(_bounded(limit=1e-9)), "perturbed_op"))
    assert (report["verdict"], report["reached"]) == ("fail", "corrected")
    where = report["first_violation"]
    assert _at(where) == (3, "velocity", "video")
    assert where["metric"] == "rel_l2" and where["value"] > where["bound"] == 1e-9


def test_mean_over_noise_std_bound_is_enforced():
    report = _verify(_pair(_claim(_bounded(mean_over_std=1e-9)), "perturbed_op"))
    where = report["first_violation"]
    assert report["verdict"] == "fail"
    assert (*_at(where), where["metric"]) == (3, MEAN, "video", tiers.MEAN_OVER_STD)


def test_bounded_claim_needs_the_tensors():
    ref, _, cand, _ = _pair(_claim(_bounded()), "perturbed_op")
    report = verify_tier(ref, cand)
    assert (report["verdict"], report["reached"]) == ("fail", None)


def test_mixed_tiers_hold_each_stream_to_its_own_claim():
    # the velocity fault is local to video, so audio stays byte-equal in a forced replay
    ok = _verify(_pair(_claim(_bounded(), BITWISE), "perturbed_op"))
    assert (ok["verdict"], ok["claimed"], ok["reached"]) == ("pass", "bounded", "bounded")
    assert ok["streams"]["audio"]["reached"] == "bitwise"
    # swapped claims: the headline tier still holds for audio, but video is over-claimed
    bad = _verify(_pair(_claim(BITWISE, _bounded()), "perturbed_op"))
    assert bad["claimed"] == "bounded" and bad["verdict"] == "fail"
    assert _at(bad["first_violation"]) == (3, "velocity", "video")


def test_fallback_certifies_no_tier():
    report = _verify(_pair(_claim(BITWISE), "hidden_fallback"))
    assert (report["verdict"], report["reached"]) == ("fail", None)
    assert "did not run the declared dispatch at steps [3]" in report["reasons"][0]


def test_different_inputs_certify_no_tier():
    ref, _ = rp.capture(_adapter(), _profile(_claim(BITWISE)), num_steps=STEPS)
    cand, _ = rp.capture(_adapter("sigma_grid"), _profile(_claim(BITWISE)), num_steps=STEPS)
    report = verify_tier(ref, cand)
    assert (report["verdict"], report["reached"]) == ("fail", None)
    assert "input mismatch: sigma grids differ" in report["reasons"]


# --- declared conditions -----------------------------------------------------------------


def _run(claim: dict, rollout: dict, replay: dict) -> dict:
    ref, ref_t = rp.capture(_adapter(), _profile(claim, **rollout), num_steps=STEPS)
    profile = _profile(claim, **replay)
    _, cand, cand_t = rp.replay(_adapter(), ref, ref_t, mode="forced", profile=profile)
    return _verify((ref, ref_t, cand, cand_t))


@pytest.mark.parametrize("side", ["reference", "candidate"])
@pytest.mark.parametrize(
    ("name", "value"),
    [("arch", "sm90"), ("precision", "bfloat16"), ("batch", "row1_of_2"), ("parallel", "tp2")],
)
def test_tier_is_not_applied_outside_its_declared_conditions(name, value, side):
    # the outputs are byte-equal: only the conditions disqualify the run
    rollout, replay = ({name: value}, {}) if side == "reference" else ({}, {name: value})
    report = _run(_claim(BITWISE), rollout, replay)
    assert (report["verdict"], report["reached"]) == ("fail", None)
    assert report["reasons"] == [
        f"{side} ran outside the declared conditions: "
        f"{name} {value!r} is not in the declared {CONDITIONS[name]}"
    ]


def test_claim_across_two_batch_layouts_covers_both():
    claim = _claim(BITWISE)
    claim["conditions"]["batch"] = ["single", "row1_of_2"]
    assert _run(claim, {}, {"batch": "row1_of_2"})["verdict"] == "pass"


def test_run_that_states_no_conditions_is_refused():
    ref, ref_t, cand, cand_t = _pair(_claim(BITWISE))
    silent = copy.deepcopy(cand)
    del silent["profile"][tiers.RUN_CONDITIONS_KEY]
    report = _verify((ref, ref_t, schema.seal_dict(silent), cand_t))
    assert report["verdict"] == "fail"
    assert "states no run_conditions" in report["reasons"][0]


@pytest.mark.parametrize(
    ("conditions", "match"),
    [
        ({}, "exactly the conditions"),
        ({k: v for k, v in CONDITIONS.items() if k != "parallel"}, "exactly the conditions"),
        ({**CONDITIONS, "arch": []}, "must list the values"),
        ({**CONDITIONS, "arch": "cpu"}, "must list the values"),
    ],
)
def test_incomplete_conditions_are_rejected_before_sealing(conditions, match):
    claim = {**_claim(BITWISE), "conditions": conditions}
    with pytest.raises(ValueError, match=match):
        rp.capture(_adapter(), _profile(claim), num_steps=STEPS)


# --- incomplete claims are never sealed ---------------------------------------------------


def _without(entry: dict, boundary: str) -> dict:
    out = copy.deepcopy(entry)
    del out["bounds"][boundary]
    return out


def _with(entry: dict, boundary: str, bound: dict) -> dict:
    out = copy.deepcopy(entry)
    out["bounds"][boundary] = bound
    return out


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"tier": "bounded"}, "needs a declared bound"),
        ({"tier": "bounded", "bounds": {}}, "needs a declared bound"),
        (_without(_bounded(), "latent"), "no bound declared for"),
        (_with(_bounded(), MEAN, {"rel_l2": 1e-3}), "stochastic step needs"),
        (_with(_bounded(), "latent", {}), "must name its metric"),
        (_with(_bounded(), "latent", {"psnr": 1.0}), "unknown bound metric"),
        (_with(_bounded(), "latent", {tiers.MEAN_OVER_STD: 1.0}), "applies to"),
        (_with(_bounded(), "latent", {"rel_l2": float("inf")}), "finite and > 0"),
        (_with(_bounded(), "latent", {"rel_l2": float("nan")}), "finite and > 0"),
        (_with(_bounded(), "latent", {"rel_l2": True}), "finite and > 0"),
        (_with(_bounded(), "other", {"rel_l2": 1.0}), "unknown boundaries"),
        (_with(_bounded(), STD, {"rel_l2": 1.0}), "byte-equal in every tier"),
        ({"tier": "bitwise", "bounds": {"latent": {"rel_l2": 1.0}}}, "takes no bounds"),
        ({"tier": "corrected", "bounds": {"latent": {"rel_l2": 1.0}}}, "takes no bounds"),
    ],
)
def test_incomplete_claim_is_rejected_before_sealing(entry, match):
    with pytest.raises(ValueError, match=match):
        rp.capture(_adapter(), _profile(_claim(entry, BITWISE)), num_steps=STEPS)


def test_headline_tier_and_stream_coverage_are_checked():
    over = {**_claim(_bounded(), BITWISE), "tier": "bitwise"}
    with pytest.raises(ValueError, match="headline tier"):
        rp.capture(_adapter(), _profile(over), num_steps=STEPS)
    with pytest.raises(ValueError, match="cover exactly the streams"):
        rp.capture(
            _adapter(), _profile(tiers.declare({"video": BITWISE}, CONDITIONS)), num_steps=STEPS
        )
    with pytest.raises(ValueError, match="needs a tier"):
        tiers.declare({"video": {"tier": "close_enough"}}, CONDITIONS)


def test_corrected_claim_needs_exported_fields_and_a_stochastic_sampler():
    with pytest.raises(ValueError, match="without exported fields"):
        rp.capture(SyntheticAVFlow(num_steps=STEPS), _profile(_claim(CORRECTED)), num_steps=STEPS)
    with pytest.raises(ValueError, match="deterministic sampler"):
        rp.capture(_adapter(stochastic=False), _profile(_claim(CORRECTED)), num_steps=STEPS)


# --- correction fields must be usable -----------------------------------------------------


class _BadExport(SyntheticAVFlow):
    """Exports the right names with unusable content at step 2 of the audio stream."""

    def __init__(self, what: str) -> None:
        super().__init__(num_steps=STEPS, export_correction=True)
        self.what = what

    def step(self, index, state, draws, solver_state):
        outputs, history = super().step(index, state, draws, solver_state)
        if self.what == "all_zero_std":
            outputs[STD] = {s: torch.zeros(1) for s in self.streams}
            outputs["latent"] = outputs[MEAN]
        elif index == 2:
            mean, std = outputs[MEAN]["audio"], outputs[STD]["audio"]
            if self.what == "mean_is_the_sample":
                outputs[MEAN]["audio"] = outputs["latent"]["audio"]
            elif self.what == "std_without_dt":
                outputs[STD]["audio"] = std * 2
            elif self.what == "nan_mean":
                outputs[MEAN]["audio"] = mean * float("nan")
            elif self.what == "nan_std":
                outputs[STD]["audio"] = std * float("nan")
            elif self.what == "negative_std":
                outputs[STD]["audio"] = -std
            elif self.what == "std_shape":
                outputs[STD]["audio"] = std.repeat(5)
        return outputs, history


@pytest.mark.parametrize(
    ("what", "step", "boundary"),
    [
        ("mean_is_the_sample", 2, MEAN),
        ("std_without_dt", 2, MEAN),
        ("nan_mean", 2, MEAN),
        ("negative_std", 2, STD),
        ("std_shape", 2, STD),
        ("all_zero_std", 0, STD),
    ],
)
def test_unusable_correction_fields_are_rejected(what, step, boundary):
    profile = _profile(_claim(CORRECTED))
    ref, ref_t = rp.capture(_BadExport(what), profile, num_steps=STEPS)
    _, cand, cand_t = rp.replay(_BadExport(what), ref, ref_t, mode="forced", profile=profile)
    report = _verify((ref, ref_t, cand, cand_t))
    assert report["verdict"] == "fail"
    where = report["first_violation"]
    assert (where["step"], where["boundary"]) == (step, boundary), where


def test_missing_correction_tensor_is_rejected():
    ref, ref_t, cand, cand_t = _pair(_claim(CORRECTED), "swap_av_positions")
    ref_t = {k: v for k, v in ref_t.items() if k != schema.tensor_key(4, MEAN, "video")}
    report = _verify((ref, ref_t, cand, cand_t))
    assert report["verdict"] == "fail"
    assert _at(report["first_violation"]) == (4, MEAN, "video")


def test_different_noise_std_breaks_bounded_and_corrected():
    class OtherStd(SyntheticAVFlow):
        def step(self, *args):
            outputs, history = super().step(*args)
            outputs[STD] = {s: torch.nextafter(v, v + 1) for s, v in outputs[STD].items()}
            return outputs, history

    for entry in (_bounded(), CORRECTED):
        profile = _profile(_claim(entry))
        ref, ref_t = rp.capture(_adapter(), profile, num_steps=STEPS)
        other = OtherStd(num_steps=STEPS, export_correction=True)
        _, cand, cand_t = rp.replay(other, ref, ref_t, mode="forced", profile=profile)
        report = _verify((ref, ref_t, cand, cand_t))
        assert (report["verdict"], report["reached"]) == ("fail", None)
        assert _at(report["first_violation"]) == (0, STD, "video")


# --- a bound cannot move after sealing ----------------------------------------------------


def _loosen(artifact: dict) -> dict:
    out = copy.deepcopy(artifact)
    out["profile"][tiers.PROFILE_KEY]["streams"]["video"]["bounds"]["velocity"]["rel_l2"] = 1.0
    return out


def test_bound_edited_after_sealing_is_rejected():
    ref, ref_t, cand, cand_t = _pair(_claim(_bounded(limit=1e-9)), "perturbed_op")
    edited = _loosen(ref)
    with pytest.raises(ValueError, match="artifact_sha256"):
        schema.verify(edited)
    report = _verify((edited, ref_t, cand, cand_t))
    assert report["verdict"] == "fail"
    assert "reference artifact invalid" in report["reasons"][0]


def test_resealed_bound_is_rejected_by_the_replay_claim_or_the_published_digest():
    claim = _claim(_bounded(limit=1e-9))
    ref, ref_t, cand, cand_t = _pair(claim, "perturbed_op")
    resealed = schema.seal_dict(_loosen(ref))
    report = _verify((resealed, ref_t, cand, cand_t))
    assert "claim different tiers or bounds" in report["reasons"][0]
    both = (resealed, ref_t, schema.seal_dict(_loosen(cand)), cand_t)
    pinned = _verify(both, expected_claim_sha256=tiers.claim_sha256(claim))
    assert pinned["verdict"] == "fail"
    assert "not the one published" in pinned["reasons"][0]


def test_replay_only_claim_needs_a_published_digest():
    claim = _claim(_bounded())
    pair = _pair(None, "perturbed_op", replay_claim=claim)
    assert "no claim digest was published" in _verify(pair)["reasons"][0]
    pinned = _verify(pair, expected_claim_sha256=tiers.claim_sha256(claim))
    assert pinned["verdict"] == "pass", pinned["reasons"]


def test_tensors_must_be_the_sealed_ones():
    ref, ref_t, cand, cand_t = _pair(_claim(_bounded()), "swap_av_positions")
    report = _verify((ref, ref_t, cand, ref_t))  # the rollout's tensors passed off as the replay's
    assert (report["verdict"], report["reached"]) == ("fail", None)
    assert "candidate tensors are not the sealed ones" in report["reasons"][0]


# --- artifacts without a claim ------------------------------------------------------------


def test_unclaimed_artifact_reports_what_it_reaches():
    report = _verify(_pair(None, "perturbed_op"))
    assert (report["verdict"], report["claimed"]) == ("unclaimed", None)
    assert report["reached"] == "corrected"


def test_a_correction_that_cannot_be_checked_against_the_draw_is_not_certified():
    ref, ref_t, cand, cand_t = _pair(_claim(CORRECTED), "swap_av_positions")
    ref_t = {k: v for k, v in ref_t.items() if k != schema.draw_key(3, "audio")}
    report = _verify((ref, ref_t, cand, cand_t))
    assert report["verdict"] == "fail"
    assert _at(report["first_violation"])[::2] == (3, "audio")


@pytest.mark.parametrize("what", ["negative_std", "nan_std"])
def test_a_std_that_is_none_does_not_lift_the_bound(what):
    class Moved(_BadExport):
        def step(self, index, *args):
            outputs, history = super().step(index, *args)
            if index == 2:
                outputs[MEAN]["audio"] = outputs[MEAN]["audio"] + 100
            return outputs, history

    profile = _profile(_claim(_bounded()))
    ref, ref_t = rp.capture(_BadExport(what), profile, num_steps=STEPS)
    _, cand, cand_t = rp.replay(Moved(what), ref, ref_t, mode="forced", profile=profile)
    report = _verify((ref, ref_t, cand, cand_t))
    assert report["verdict"] == "fail" and report["reached"] is None


@pytest.mark.parametrize("entry", [{"tier": "bitwise"}, _bounded()])
def test_equal_nans_reach_no_tier(entry):
    profile = _profile(_claim(entry))
    ref, ref_t = rp.capture(_BadExport("nan_mean"), profile, num_steps=STEPS)
    _, cand, cand_t = rp.replay(_BadExport("nan_mean"), ref, ref_t, mode="forced", profile=profile)
    report = _verify((ref, ref_t, cand, cand_t))
    assert report["verdict"] == "fail" and report["streams"]["audio"]["reached"] is None
    assert _at(report["first_violation"]) == (2, MEAN, "audio")
