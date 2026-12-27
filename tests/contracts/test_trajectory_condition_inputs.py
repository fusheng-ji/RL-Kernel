# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Condition inputs in the denoising-trajectory contract: every integration bug is reported
with its field and sample before the first replayed step, and a missing record never passes."""

from __future__ import annotations

import copy
import json
import types

import pytest
import torch

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.contracts.trajectory import schema
from rl_engine.validation.trajectory import condition_reference as cr
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.adapters import wan_i2v_conditions as wan
from rl_engine.validation.trajectory.synthetic import DECLARED_DISPATCH, SyntheticAVFlow

STEPS = 4
IDS = ("p0", "p1", "p2")
ABSENT = {"text_features": "no text encoder; the token ids are recorded"}
GOLDEN_SHA256 = "b180b35c7222d79f4a174ecb9511f7293063f57c27be5092f0e2f2067c3b665b"
VISION = ("vision_features", "vit_pixels", "vit_position_ids")


def _fields(index: int) -> dict[str, tuple[str, torch.Tensor]]:
    """One sample of an image-editing model. All samples have the same shapes."""

    g = torch.Generator().manual_seed(100 + index)
    return {
        "vae_pixels": ("pixels", torch.randn(3, 8, 8, generator=g)),
        "vit_pixels": ("pixels", torch.randn(4, 12, generator=g)),
        "vit_position_ids": ("position_ids", torch.arange(4)),
        "vae_latents": ("vae_latents", torch.randn(4, 2, 2, generator=g)),
        "vision_features": ("vision_features", torch.randn(4, 6, generator=g)),
        "text_token_ids": ("text_tokens", torch.randint(0, 99, (5,), generator=g)),
        "text_mask": ("mask", torch.ones(5, dtype=torch.long)),
        "target_position_ids": ("position_ids", torch.arange(8)),
    }


def _record(fault: str | None = None, *, absent=ABSENT, keep=False) -> cond.ConditionRecorder:
    rec = cond.ConditionRecorder(absent=absent, keep_tensors=keep)
    source = {"grouped": (0, 0, 0), "swapped": (0, 2, 1)}.get(fault or "", (0, 1, 2))
    for sample_id, index in zip(IDS, source):
        fields, posterior = _fields(index), "mean"
        if fault == "vision_skipped":
            fields = {k: v for k, v in fields.items() if k not in VISION}
        elif fault == "half_positions":
            fields["target_position_ids"] = ("position_ids", torch.arange(4))
        elif fault == "renumbered_positions":
            fields["target_position_ids"] = ("position_ids", torch.arange(4).repeat(2))
        elif fault == "sampled_latents":
            posterior = "sampled"
            fields["vae_latents"] = ("vae_latents", fields["vae_latents"][1] + 0.1)
        elif fault == "pixel_dtype":
            fields["vae_pixels"] = ("pixels", fields["vae_pixels"][1].double())
        elif fault == "vision_rounding":
            fields["vision_features"] = ("vision_features", fields["vision_features"][1] * 1.01)
        elif fault == "vision_shape":
            fields["vision_features"] = ("vision_features", fields["vision_features"][1][:2])
        for name, (kind, tensor) in fields.items():
            extra = {"posterior": posterior} if kind == "vae_latents" else {}
            rec.add(sample_id, name, tensor, kind=kind, **extra)
    return rec


class ConditionedFlow(SyntheticAVFlow):
    def __init__(self, conditions=None, **kwargs) -> None:
        super().__init__(num_steps=STEPS, **kwargs)
        self.conditions, self.steps_run = conditions, 0

    def condition_inputs(self):
        return None if self.conditions is None else self.conditions.record()

    def step(self, *args, **kwargs):
        self.steps_run += 1
        return super().step(*args, **kwargs)


def _profile() -> dict:
    return rp.build_profile("cpu_fp32_synthetic", dispatch=DECLARED_DISPATCH)


def _capture(conditions=None):
    return rp.capture(ConditionedFlow(conditions), _profile(), num_steps=STEPS)


@pytest.fixture(scope="module")
def rollout():
    return _capture(_record())


# --- the field in the artifact ------------------------------------------------------------


def _plain_recorder(**extra) -> schema.TrajectoryRecorder:
    x = torch.arange(6.0).reshape(1, 6)
    rec = schema.TrajectoryRecorder(
        streams=("video",),
        boundaries=("latent",),
        state_boundary="latent",
        initial_state={"video": x},
        sigma_grids={"video": [1.0, 0.5, 0.0]},
        num_steps=2,
        model={"name": "m"},
        solver={"family": "euler"},
        profile={"profile_id": "p"},
        rng_kind="none",
        **extra,
    )
    for i in range(2):
        rec.record_step(i, outputs={"latent": {"video": x * (i + 2)}})
    return rec


def test_artifact_without_conditions_keeps_its_hash():
    # The hash this trajectory had before the field existed.
    artifact = _plain_recorder().seal()
    assert artifact["artifact_sha256"] == GOLDEN_SHA256
    assert cond.ARTIFACT_KEY not in artifact
    schema.verify(artifact)


def test_conditions_are_sealed_and_survive_json(rollout):
    artifact = json.loads(json.dumps(rollout[0]))
    schema.verify(artifact)
    assert [s["sample_id"] for s in artifact["condition_inputs"]["samples"]] == list(IDS)
    fields = artifact["condition_inputs"]["samples"][0]["fields"]
    assert fields["vae_latents"]["posterior"] == "mean"
    fields["vae_latents"]["posterior"] = "sampled"
    with pytest.raises(ValueError, match="artifact_sha256"):
        schema.verify(artifact)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s.update(sample_id=""), "unique non-empty"),
        (lambda s: s.update(fields=None), "mappings"),
        (lambda s: s["fields"]["vae_latents"].pop("posterior"), "which posterior"),
        (lambda s: s["fields"]["vae_pixels"].update(posterior="mean"), "only VAE latents"),
        (lambda s: s["fields"]["vae_pixels"].update(kind="image"), "kind must be one of"),
        (lambda s: s["fields"]["vae_pixels"].pop("sha256"), "needs kind, sha256"),
        (lambda s: s["absent"].update(text_features=" "), "needs a reason"),
        (lambda s: s["absent"].update(pixels="none"), "both recorded and declared absent"),
        (lambda s: s["absent"].update(audio="none"), "absent kind"),
    ],
)
def test_malformed_record_is_refused_even_when_resealed(rollout, change, message):
    record = copy.deepcopy(rollout[0]["condition_inputs"])
    change(record["samples"][0])
    with pytest.raises(ValueError, match=message):
        _plain_recorder(condition_inputs=record)
    with pytest.raises(ValueError, match=message):
        schema.seal_dict({**rollout[0], "condition_inputs": record})


def test_recorder_refuses_a_field_recorded_twice():
    rec = cond.ConditionRecorder()
    rec.add("a", "x", torch.zeros(1), kind="pixels")
    with pytest.raises(ValueError, match="already recorded"):
        rec.add("a", "x", torch.zeros(1), kind="pixels")
    with pytest.raises(ValueError, match="at least one sample"):
        cond.ConditionRecorder().record()


# --- the check before the first step ------------------------------------------------------


@pytest.mark.parametrize("mode", rp.MODES)
def test_same_conditions_replay_and_vision_features_are_named_as_not_compared(rollout, mode):
    adapter = ConditionedFlow(_record("vision_rounding"))
    report, artifact, _ = rp.replay(adapter, *rollout, mode=mode, profile=_profile())
    assert report["verdict"] == "pass", report["reasons"]
    assert adapter.steps_run == STEPS
    conditions = report["condition_inputs"]
    assert (conditions["status"], conditions["compared"]) == ("match", 21)
    assert [(n["sample"], n["field"]) for n in conditions["not_compared"]] == [
        (s, "vision_features") for s in IDS
    ]
    assert not any(n["same_bytes"] for n in conditions["not_compared"])
    assert any("vision_features" in line for line in report["not_run"])
    assert artifact["condition_inputs"] != rollout[0]["condition_inputs"]


OTHER_SAMPLE = {"text_token_ids", "vae_latents", "vae_pixels", "vit_pixels"}


@pytest.mark.parametrize(
    "fault, samples, fields",
    [
        ("vision_skipped", IDS, {*VISION}),
        ("grouped", ("p1", "p2"), OTHER_SAMPLE),
        ("swapped", ("p1", "p2"), OTHER_SAMPLE),
        ("half_positions", IDS, {"target_position_ids"}),
        ("renumbered_positions", IDS, {"target_position_ids"}),
        ("sampled_latents", IDS, {"vae_latents"}),
        ("pixel_dtype", IDS, {"vae_pixels"}),
        ("vision_shape", IDS, {"vision_features"}),
    ],
)
def test_fault_stops_before_the_first_step_with_field_and_sample(rollout, fault, samples, fields):
    adapter = ConditionedFlow(_record(fault))
    with pytest.raises(cond.ConditionInputMismatch) as stopped:
        rp.replay(adapter, *rollout, mode="forced", profile=_profile())
    assert adapter.steps_run == 0
    found = stopped.value.mismatches
    assert {(m["sample"], m["field"]) for m in found} == {(s, f) for s in samples for f in fields}
    assert samples[0] in str(stopped.value) and sorted(fields)[0] in str(stopped.value)


def test_mismatch_names_the_sample_whose_value_was_used(rollout):
    report = cond.compare_conditions(rollout[0]["condition_inputs"], _record("swapped").record())
    assert {(m["sample"], m["same_as"]) for m in report["mismatches"]} == {
        ("p1", "p2"),
        ("p2", "p1"),
    }
    assert "p1 text_token_ids: content differs; it holds the value of sample p2" in [
        cond.describe(m) for m in report["mismatches"]
    ]


# --- missing is not a match ---------------------------------------------------------------


def test_encoder_skipped_on_both_sides_is_reported_as_not_recorded():
    # Two sides with the same bug have the same bytes; only the completeness rule sees it.
    both = _record("vision_skipped").record()
    report = cond.compare_conditions(both, copy.deepcopy(both))
    assert report["status"] == "mismatch"
    assert {m["field"] for m in report["mismatches"]} == {"vision_features"}
    assert {m["why"] for m in report["mismatches"]} == {
        f"not recorded by the {side}, and no reason given" for side in ("rollout", "replay")
    }
    declared = {**ABSENT, "vision_features": "this recipe uses the VAE only"}
    a, b = (_record("vision_skipped", absent=declared).record() for _ in range(2))
    report = cond.require_match(a, b)
    assert {(e["sample"], e["kind"]) for e in report["absent"]} == {
        (s, k) for s in IDS for k in declared
    }


@pytest.mark.parametrize("recorded_by", ["rollout", "replay"])
def test_record_on_one_side_only_is_not_a_pass(rollout, recorded_by):
    other = "replay" if recorded_by == "rollout" else "rollout"
    reference = rollout if recorded_by == "rollout" else _capture()
    adapter = ConditionedFlow(None if recorded_by == "rollout" else _record())
    with pytest.raises(cond.ConditionInputMismatch, match=f"the {other} recorded no condition"):
        rp.replay(adapter, *reference, mode="forced", profile=_profile())
    assert adapter.steps_run == 0


def test_old_artifacts_still_replay_and_say_conditions_were_not_recorded():
    reference = _capture()
    report, _, _ = rp.replay(
        SyntheticAVFlow(num_steps=STEPS), *reference, mode="forced", profile=_profile()
    )
    assert report["verdict"] == "pass"
    assert "condition inputs: not recorded by either side" in report["not_run"]
    assert "condition_inputs" not in report
    with pytest.raises(cond.ConditionInputMismatch, match="neither side"):
        cond.require_match(None, None)


def test_sample_missing_or_out_of_order(rollout):
    record = rollout[0]["condition_inputs"]
    shorter = {**record, "samples": record["samples"][:2]}
    for a, b, side in ((record, shorter, "replay"), (shorter, record, "rollout")):
        (found,) = cond.compare_conditions(a, b)["mismatches"]
        assert (found["sample"], found["why"]) == ("p2", f"sample missing in the {side}")
    turned = {**record, "samples": record["samples"][::-1]}
    (found,) = cond.compare_conditions(record, turned)["mismatches"]
    assert "sample order differs" in found["why"]


def _part(record, *ids):
    return {**record, "samples": [s for s in record["samples"] if s["sample_id"] in ids]}


def test_micro_batch_is_checked_against_the_records_of_several_rollout_batches():
    rollout, replay = _record().record(), _record().record()
    ranks = [_part(rollout, "p0", "p1"), _part(rollout, "p0", "p1"), _part(rollout, "p2")]
    micro_batch = {**replay, "samples": [replay["samples"][2], replay["samples"][0]]}
    expected = cond.select_samples(ranks, ["p2", "p0"])
    assert cond.require_match(expected, micro_batch)["status"] == "match"
    with pytest.raises(KeyError, match="p9"):
        cond.select_samples(ranks, ["p9"])
    with pytest.raises(ValueError, match="unique"):
        cond.select_samples(ranks, ["p0", "p0"])


def test_a_sample_must_be_the_same_on_every_rank():
    first, second = _record().record(), _record("half_positions").record()
    with pytest.raises(cond.ConditionInputMismatch, match="p1 target_position_ids"):
        cond.select_samples([_part(first, "p0", "p1"), _part(second, "p1")], ["p0"])


def test_no_verdict_or_tier_is_given_across_different_conditions(rollout):
    candidate, _ = _capture(_record("swapped"))
    report = cmp.compare(rollout[0], candidate)
    assert report["verdict"] == "fail" and not report["steps"]
    assert any("condition inputs: p1 vae_latents" in r for r in report["reasons"])
    tier = cmp.verify_tier(rollout[0], candidate)
    assert (tier["verdict"], tier["reached"]) == ("fail", None)


# --- offline comparison with the official pipeline ----------------------------------------


@pytest.fixture
def files(tmp_path):
    def save(name: str, fault: str | None = None, fp32_scale: float = 1.0) -> str:
        rec = _record(fault, keep=True)
        for i, sample_id in enumerate(IDS):
            twin = _fields(i)["vision_features"][1] * fp32_scale
            rec.add(sample_id, "vision_features.fp32", twin, kind="vision_features")
        path = str(tmp_path / name)
        cr.save_conditions(path, rec.record(), rec.tensors)
        return path

    return save


def _run(*args: str) -> int:
    return cr.main([*args])


def test_command_needs_a_limit_to_judge_vision_features(files, tmp_path, capsys):
    pair = ("--run", files("run.pt", "vision_rounding"), "--reference", files("ref.pt"))
    assert _run(*pair) == cr.EXIT_CODES["incomplete"]
    assert "not judged p0 vision_features: no limit given" in capsys.readouterr().out
    out = str(tmp_path / "report.json")
    assert _run(*pair, "--max-rel-l2", "vision_features=0.02", "--json", out) == 0
    with open(out, encoding="utf-8") as f:
        report = json.load(f)
    native = [m for m in report["measured"] if m["field"] == "vision_features"]
    assert [m["rel_l2"] for m in native] == pytest.approx([0.01] * 3, rel=1e-4)
    assert _run(*pair, "--max-rel-l2", "vision_features=0.005") == cr.EXIT_CODES["fail"]


def test_command_separates_rounding_from_an_implementation_difference(files):
    rule = ("--expect-difference", "vision_features=BF16 rounding, judged in FP32")
    rule += ("--max-rel-l2", "vision_features.fp32=1e-4")
    reference = ("--reference", files("ref.pt"))
    rounding = files("rounding.pt", "vision_rounding", 1 + 1e-6)
    assert _run("--run", rounding, *reference, *rule) == 0
    different = files("different.pt", "vision_rounding", 1.01)
    assert _run("--run", different, *reference, *rule) == cr.EXIT_CODES["fail"]


def test_command_reports_what_the_replay_check_cannot_see(files, capsys):
    # Rollout and trainer both skipped the vision encoder; the official pipeline did not.
    limits = ("--max-rel-l2", "vision_features=0", "--max-rel-l2", "vision_features.fp32=0")
    args = ("--run", files("run.pt", "vision_skipped"), "--reference", files("ref.pt"), *limits)
    assert _run(*args) == cr.EXIT_CODES["fail"]
    assert "p0 vit_pixels: missing in the rollout" in capsys.readouterr().out


def test_command_prints_an_expected_difference_and_accepts_it(files, capsys):
    limits = ("--max-rel-l2", "vision_features=0", "--max-rel-l2", "vision_features.fp32=0")
    args = ("--run", files("run.pt", "sampled_latents"), "--reference", files("ref.pt"), *limits)
    assert _run(*args) == cr.EXIT_CODES["fail"]
    capsys.readouterr()
    assert _run(*args, "--expect-difference", "vae_latents=the recipe samples") == 0
    out = capsys.readouterr().out
    assert "posterior differs" in out and "the recipe samples" in out
    with pytest.raises(ValueError, match="not a recorded field"):
        _run(*args, "--expect-difference", "vae_latent=typo")
    with pytest.raises(SystemExit):
        _run(*args, "--max-rel-l2", "vision_features")


def test_command_reads_a_sealed_artifact_without_tensors(files, rollout, tmp_path):
    path = str(tmp_path / "rollout.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rollout[0], f)
    record, tensors = cr.load_conditions(path)
    assert not tensors
    other = _record("vision_rounding").record()
    report = cr.compare_with_reference(record, other, max_rel_l2={"vision_features": 1.0})
    assert report["verdict"] == "incomplete"
    assert {n["why"] for n in report["not_judged"]} == {"no tensors to measure"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_plain_recorder().seal(), f)
    with pytest.raises(ValueError, match="recorded no condition inputs"):
        cr.load_conditions(path)


def test_command_refuses_tensors_that_are_not_the_recorded_ones(tmp_path):
    rec = _record(keep=True)
    rec.tensors[cond.condition_key("p1", "vae_latents")][0] += 1
    path = str(tmp_path / "edited.pt")
    cr.save_conditions(path, rec.record(), rec.tensors)
    with pytest.raises(ValueError, match="p1 vae_latents is not the recorded tensor"):
        cr.load_conditions(path)


@pytest.mark.parametrize("allowed", [True, False])
def test_fp32_weights_turns_tf32_off_and_puts_everything_back(monkeypatch, allowed):
    switches = (torch.backends.cudnn, torch.backends.cuda.matmul)
    for switch in switches:
        monkeypatch.setattr(switch, "allow_tf32", allowed)
    module = torch.nn.Linear(4, 4).to(torch.bfloat16)
    before = [(p, p.data_ptr(), p.detach().clone()) for p in module.parameters()]
    with pytest.raises(RuntimeError), cr.fp32_weights(module) as fp32:
        assert fp32(torch.ones(1, 4)).dtype == torch.float32
        assert not any(switch.allow_tf32 for switch in switches)
        raise RuntimeError
    assert all(switch.allow_tf32 is allowed for switch in switches)
    for (param, pointer, value), now in zip(before, module.parameters()):
        assert now is param and now.data_ptr() == pointer and torch.equal(now, value)


# --- the Wan image-to-video recorder ------------------------------------------------------


class _Gaussian:
    def __init__(self, mean) -> None:
        self.mean = mean

    def mode(self):
        return self.mean

    def sample(self, generator=None):
        return self.mean + 1


class _Vae(torch.nn.Module):
    def encode(self, x):
        return types.SimpleNamespace(latent_dist=_Gaussian(x[:, :2, ::4, ::4, ::4]))


class _TextEncoder(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        return (input_ids * attention_mask)[..., None].float()


class _WanPipeline:
    """The four calls that Diffusers' and vLLM-Omni's Wan image-to-video pipelines share."""

    vae_scale_factor_temporal = 4
    config = types.SimpleNamespace(expand_timesteps=False)

    def __init__(self, sample_mode: str = "mode", transformer=None) -> None:
        self.vae, self.text_encoder = _Vae(), _TextEncoder()
        self.sample_mode, self.transformer = sample_mode, transformer

    def encode_prompt(self, prompt, negative_prompt, prompt_embeds=None):
        def encode(texts):
            ids = torch.tensor([[ord(c) for c in t.ljust(8, "\0")] for t in texts])
            return self.text_encoder(ids, attention_mask=(ids > 0).long())

        return (
            encode(prompt) if prompt_embeds is None else prompt_embeds,
            None if negative_prompt is None else encode(negative_prompt),
        )

    def prepare_latents(self, image, num_frames):
        video = torch.cat([image[:, :, None], image.new_zeros(*image.shape[:2], 4, 8, 8)], dim=2)
        dist = self.vae.encode(video[:, :, :num_frames]).latent_dist
        latents = getattr(dist, self.sample_mode)()
        mask = torch.zeros(latents.shape[0], 4, *latents.shape[2:])
        mask[:, :, 0] = 1
        return torch.zeros_like(latents), torch.cat([mask, latents], dim=1)

    def __call__(self, image, prompt, negative_prompt, num_frames, prompt_embeds=None, **_):
        self.encode_prompt(prompt, negative_prompt, prompt_embeds=prompt_embeds)
        self.prepare_latents(image, num_frames=num_frames)
        if self.transformer is not None:
            self.transformer(hidden_states=None)


def _wan_record(pipe, ids=("a", "b"), prompts=("cat", "dog"), **kwargs):
    recorder = cond.ConditionRecorder(absent=wan.ABSENT)
    image = torch.stack([torch.full((3, 8, 8), float(i)) for i in range(len(ids))])
    with wan.WanI2VConditionTap(pipe).recording(recorder, ids):
        pipe(image, list(prompts), ["blur"] * len(ids), num_frames=5, **kwargs)
    return recorder.record()


def test_wan_tap_records_each_row_of_a_batch_like_a_single_request():
    pipe = _WanPipeline()
    both = _wan_record(pipe)
    single = _wan_record(pipe, ids=("a",), prompts=("cat",))
    assert both["samples"][0] == single["samples"][0]
    fields = both["samples"][1]["fields"]
    assert {n: e["kind"] for n, e in fields.items()} == {
        "first_frame_mask": "mask",
        "negative_prompt_embeds": "text_features",
        "negative_text_attention_mask": "mask",
        "negative_text_token_ids": "text_tokens",
        "prompt_embeds": "text_features",
        "text_attention_mask": "mask",
        "text_token_ids": "text_tokens",
        "vae_latents": "vae_latents",
        "vae_pixels": "pixels",
    }
    assert fields["vae_latents"]["posterior"] == "mean"
    cond.require_match(both, _wan_record(_WanPipeline()))
    # nothing stays patched
    assert not {"encode_prompt", "prepare_latents"} & set(vars(pipe))
    assert "encode" not in vars(pipe.vae) and not pipe.text_encoder._forward_pre_hooks


def test_wan_tap_sees_a_sampled_posterior_and_swapped_prompts():
    reference = _wan_record(_WanPipeline())
    sampled = cond.compare_conditions(reference, _wan_record(_WanPipeline("sample")))
    assert {m["field"] for m in sampled["mismatches"]} == {"vae_latents"}
    assert "posterior differs" in sampled["mismatches"][0]["why"]
    swapped = cond.compare_conditions(
        reference, _wan_record(_WanPipeline(), prompts=("dog", "cat"))
    )
    assert {(m["sample"], m["field"]) for m in swapped["mismatches"]} == {
        (s, f) for s in ("a", "b") for f in ("prompt_embeds", "text_token_ids")
    }


def test_wan_tap_refuses_what_it_cannot_observe():
    with pytest.raises(ValueError, match="passed in, not encoded"):
        _wan_record(_WanPipeline(), prompt_embeds=torch.zeros(2, 8, 1))
    blended = _WanPipeline()
    blended.config = types.SimpleNamespace(expand_timesteps=True)
    with pytest.raises(ValueError, match="only the A14B layout"):
        wan.WanI2VConditionTap(blended)
    clip = _WanPipeline()
    clip.image_encoder = object()
    with pytest.raises(ValueError, match="image encoder"):
        wan.WanI2VConditionTap(clip)


def test_wan_official_record_stops_at_the_transformer():
    stop = wan._StopAtTransformer(types.SimpleNamespace(), "cpu", torch.float32)
    recorder = cond.ConditionRecorder(absent=wan.ABSENT)
    sample = {"sample_id": "a", "prompt": ["cat"], "negative_prompt": ["blur"]}
    sample.update(height=8, width=8, num_frames=5)
    image = torch.zeros(1, 3, 8, 8)
    wan.record_until_transformer(_WanPipeline(transformer=stop), sample, image, recorder)
    assert recorder.record()["samples"][0] == _wan_record(_WanPipeline())["samples"][0]
