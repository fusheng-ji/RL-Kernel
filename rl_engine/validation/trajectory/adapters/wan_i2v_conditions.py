# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record what a Wan 2.2 A14B image-to-video pipeline conditions on.

:class:`WanI2VConditionTap` works on Diffusers' ``WanImageToVideoPipeline`` and on
vLLM-Omni's ``Wan22I2VPipeline``: both call the same ``encode_prompt``, ``prepare_latents``,
``text_encoder`` and ``vae.encode``, and neither is modified or imported here. The pipeline
must encode the text itself: a trainer that receives embeddings records those with
``ConditionRecorder.add``.

Run as a command, it writes the official pipeline's record of a list of samples, for
``condition_reference --reference``::

    python -m rl_engine.validation.trajectory.adapters.wan_i2v_conditions \\
        --model Wan2.2-I2V-A14B-Diffusers --samples samples.json --out official.pt

``samples.json`` is a list of ``{"sample_id", "image", "prompt", "negative_prompt",
"height", "width", "num_frames"}``. The command calls the pipeline itself and stops it at the
first transformer call, so the transformers are never loaded.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import types
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch

from rl_engine.contracts.trajectory.condition_inputs import ConditionRecorder
from rl_engine.validation.trajectory.condition_reference import save_conditions

ABSENT = {
    "vision_features": "Wan2.2 A14B has no image encoder",
    "position_ids": "the transformer derives its rotary positions from the latent shape",
}


@contextlib.contextmanager
def _patched(owner: Any, name: str, value: Any) -> Iterator[None]:
    """Shadow a method on one instance, and leave the instance as it was."""

    shadowed, before = name in vars(owner), getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        delattr(owner, name)
        if shadowed:
            setattr(owner, name, before)


def _row(tensor: Any, index: int, rows: int) -> Any:
    if tensor.shape[0] not in (1, rows):
        raise ValueError(f"expected 1 or {rows} rows, got {tensor.shape[0]}")
    return tensor[index if tensor.shape[0] == rows else 0]


class WanI2VConditionTap:
    """Observes one pipeline. Nothing is recorded outside :meth:`recording`."""

    def __init__(self, pipeline: Any) -> None:
        config = getattr(pipeline, "config", None)
        if getattr(pipeline, "expand_timesteps", getattr(config, "expand_timesteps", False)):
            raise ValueError(
                "only the A14B layout (mask and latents as extra channels) is supported"
            )
        if getattr(pipeline, "image_encoder", None) is not None:
            raise ValueError("Wan image-to-video models with an image encoder are not supported")
        self.pipeline = pipeline

    @contextlib.contextmanager
    def recording(self, recorder: ConditionRecorder, sample_ids: Sequence[str]) -> Iterator[None]:
        """Record one pipeline call; ``sample_ids`` names its rows in batch order."""

        pipe, ids = self.pipeline, list(sample_ids)
        encode_prompt, prepare_latents = pipe.encode_prompt, pipe.prepare_latents
        vae_encode = pipe.vae.encode
        posterior: list[str] = []
        texts: list[tuple[Any, Any]] = []

        def add(name: str, tensor: Any, kind: str, **extra: Any) -> None:
            for index, sample_id in enumerate(ids):
                recorder.add(sample_id, name, _row(tensor, index, len(ids)), kind=kind, **extra)

        def tapped_prompt(*args: Any, **kwargs: Any) -> Any:
            texts.clear()
            out = encode_prompt(*args, **kwargs)
            encoded = [(prefix, e) for prefix, e in zip(("", "negative_"), out) if e is not None]
            if len(encoded) != len(texts):
                raise ValueError("the text embeddings were passed in, not encoded by the pipeline")
            for (prefix, embeds), (token_ids, mask) in zip(encoded, texts):
                add(f"{prefix}prompt_embeds", embeds, "text_features")
                add(f"{prefix}text_token_ids", token_ids, "text_tokens")
                add(f"{prefix}text_attention_mask", mask, "mask")
            return out

        def tapped_encode(*args: Any, **kwargs: Any) -> Any:
            out = vae_encode(*args, **kwargs)
            dist = out.latent_dist
            for method, name in (("mode", "mean"), ("sample", "sampled")):
                original = getattr(dist, method)

                def called(*a: Any, _original: Any = original, _name: str = name, **k: Any) -> Any:
                    posterior.append(_name)
                    return _original(*a, **k)

                setattr(dist, method, called)
            return out

        def tapped_latents(image: Any, *args: Any, **kwargs: Any) -> Any:
            posterior.clear()
            out = prepare_latents(image, *args, **kwargs)
            condition, channels = out[1], pipe.vae_scale_factor_temporal
            add("vae_pixels", image, "pixels")
            add("first_frame_mask", condition[:, :channels], "mask")
            used = posterior[-1] if posterior else None
            add("vae_latents", condition[:, channels:], "vae_latents", posterior=used)
            return out

        def saw_text(module: Any, args: Any, kwargs: Any) -> None:
            given = [*args, *(kwargs[k] for k in ("input_ids", "attention_mask") if k in kwargs)]
            texts.append((given[0], given[1]))

        hook = pipe.text_encoder.register_forward_pre_hook(saw_text, with_kwargs=True)
        try:
            with (
                _patched(pipe, "encode_prompt", tapped_prompt),
                _patched(pipe, "prepare_latents", tapped_latents),
                _patched(pipe.vae, "encode", tapped_encode),
            ):
                yield
        finally:
            hook.remove()


class _ReachedTransformer(Exception):
    pass


class _StopAtTransformer(torch.nn.Module):
    """Stands in for the transformer: the pipeline reads its config, then calls it once."""

    def __init__(self, config: Any, device: Any, dtype: torch.dtype) -> None:
        super().__init__()
        self.config, self.device, self.dtype = config, device, dtype

    def cache_context(self, name: str) -> Any:
        return contextlib.nullcontext()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise _ReachedTransformer


def record_until_transformer(
    pipeline: Any, sample: Mapping[str, Any], image: Any, recorder: ConditionRecorder
) -> None:
    """Call ``pipeline`` for one sample; its transformer must be :class:`_StopAtTransformer`."""

    with WanI2VConditionTap(pipeline).recording(recorder, [sample["sample_id"]]):
        with contextlib.suppress(_ReachedTransformer), torch.no_grad():
            pipeline(
                image=image,
                prompt=sample["prompt"],
                negative_prompt=sample["negative_prompt"],
                height=sample["height"],
                width=sample["width"],
                num_frames=sample["num_frames"],
                num_inference_steps=1,
                output_type="latent",
            )


def load_official(model: str, *, device: str, dtype: torch.dtype) -> Any:
    """Diffusers' pipeline without its transformers; the VAE is FP32, as Diffusers documents."""

    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel

    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(
        model, vae=vae, transformer=None, transformer_2=None, torch_dtype=dtype
    ).to(device)
    config = WanTransformer3DModel.load_config(model, subfolder="transformer")
    stop = _StopAtTransformer(types.SimpleNamespace(**config), torch.device(device), dtype)
    pipe.transformer = pipe.transformer_2 = stop
    return pipe


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--model", required=True, help="checkpoint in the Diffusers layout")
    parser.add_argument("--samples", required=True, help="JSON list, see the module docstring")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument(
        "--no-cudnn-attention",
        action="store_true",
        help="as in a process that imported vLLM; needed for equal text features",
    )
    args = parser.parse_args(argv)
    if args.no_cudnn_attention:
        torch.backends.cuda.enable_cudnn_sdp(False)

    from PIL import Image

    with open(args.samples, encoding="utf-8") as f:
        samples = json.load(f)
    pipe = load_official(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    recorder = ConditionRecorder(absent=ABSENT, keep_tensors=True)
    for sample in samples:
        with Image.open(sample["image"]) as image:
            record_until_transformer(pipe, sample, image.convert("RGB"), recorder)
    save_conditions(args.out, recorder.record(), recorder.tensors)
    print(f"recorded {len(samples)} samples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
