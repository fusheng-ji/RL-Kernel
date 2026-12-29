# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The Wan image-to-video condition recorder on a stand-in pipeline."""

from __future__ import annotations

import types

import pytest
import torch

from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.validation.trajectory.adapters import wan_i2v_conditions as wan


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
