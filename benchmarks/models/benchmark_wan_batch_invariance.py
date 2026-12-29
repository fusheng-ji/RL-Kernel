# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Batch invariance, gradient repeatability and step time of diffusers Wan, stock and switched.

Needs a local diffusers checkpoint, for example Wan2.1-T2V-1.3B-Diffusers, and one GPU:

    python -m benchmarks.models.benchmark_wan_batch_invariance \
        --model /path/to/Wan2.1-T2V-1.3B-Diffusers --size 6x60x104 --output result.json

``--size`` is the latent size, frames x height x width. ``--lora`` adds a rank-32 adapter with
random non-zero weights, so its layers take part in every comparison.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path

import torch

from rl_engine.integrations.diffusers import (
    BatchInvarianceReport,
    check_batch_invariance,
    make_wan_batch_invariant,
    stack_samples,
)
from rl_engine.validation.common.batch_invariance import bits_equal

PROMPTS = (
    "A cat walks on the grass, realistic style.",
    "Two boxers fight on a spotlighted stage, dynamic camera, cinematic lighting.",
    "A slow aerial shot of waves breaking on a rocky coast at sunset.",
    "A chef slices vegetables quickly in a busy restaurant kitchen.",
)
NEGATIVE = "overexposed, static, blurred details, subtitles, worst quality, low quality"
BACKENDS = ("_native_cudnn", "_native_flash", "_native_efficient")
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"]


def encode(model: str, texts: tuple[str, ...]) -> list[torch.Tensor]:
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(f"{model}/tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(f"{model}/text_encoder", torch_dtype=torch.bfloat16)
    encoder = encoder.to("cuda").eval()
    embeddings = []
    for text in texts:
        inputs = tokenizer(
            [text], padding="max_length", max_length=512, truncation=True, return_tensors="pt"
        ).to("cuda")
        with torch.no_grad():
            hidden = encoder(inputs.input_ids, inputs.attention_mask).last_hidden_state
        hidden[:, int(inputs.attention_mask.sum()) :] = 0
        embeddings.append(hidden)
    return embeddings


def load(model: str, lora_dtype: torch.dtype | None):
    from diffusers import WanTransformer3DModel
    from diffusers.utils import logging

    logging.set_verbosity_error()  # one notice per backend change otherwise

    transformer = WanTransformer3DModel.from_pretrained(
        model, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    transformer.requires_grad_(False)
    if lora_dtype is not None:
        from peft import LoraConfig

        torch.manual_seed(5)  # peft draws the A matrices from the global generator
        transformer.add_adapter(LoraConfig(r=32, lora_alpha=32, target_modules=LORA_TARGETS))
        generator = torch.Generator().manual_seed(5)
        for name, parameter in transformer.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.to(lora_dtype)
            if "lora_B" in name:
                noise = torch.randn(parameter.shape, generator=generator)
                parameter.data.copy_(noise * 0.01)
    return transformer.to("cuda").eval()


def switch(transformer, backend: str, on: bool, per_sample: tuple[str, ...] = ()):
    """The switch, or the same pinned backend with the stock timestep MLP."""

    if on:
        return make_wan_batch_invariant(
            transformer, attention_backend=backend, per_sample=per_sample
        )

    @contextlib.contextmanager
    def pinned():
        transformer.set_attention_backend(backend)
        try:
            yield
        finally:
            transformer.reset_attention_backend()

    return pinned()


def check_row(reports: list[BatchInvarianceReport]) -> dict:
    """One row of the ``check`` part: the reports of all timesteps together."""

    operators: dict[str, float] = {}
    for op in (op for report in reports for op in report.differing_operators):
        operators[op.name] = max(op.max_relative_rms, operators.get(op.name, 0.0))
    outputs = [sample for report in reports for sample in report.samples]
    return {
        "equal": sum(sample.equal for sample in outputs),
        "total": len(outputs),
        "differing_operators": operators,
        "unexplained": any(report.unexplained for report in reports),
        "checked": min(len(report.operators) for report in reports),
    }


def seconds(call, repeats: int) -> dict[str, float]:
    times = []
    for _ in range(repeats + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    times = times[1:]  # the first call warms up allocator and kernels
    return {"median": statistics.median(times), "min": min(times), "max": max(times)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", default="6x60x104")
    parser.add_argument("--lora", choices=("none", "bf16", "fp32"), default="none")
    parser.add_argument("--timesteps", default="1000,923,818,429,250")
    parser.add_argument("--parts", default="check,gradient,time")
    parser.add_argument("--per-sample", default="", help="comma-separated module patterns")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    per_sample = tuple(p for p in args.per_sample.split(",") if p)
    shape = tuple(int(n) for n in args.size.split("x"))
    dtype = {"none": None, "bf16": torch.bfloat16, "fp32": torch.float32}[args.lora]
    *prompts, negative = encode(args.model, (*PROMPTS, NEGATIVE))
    torch.cuda.empty_cache()
    transformer = load(args.model, dtype)
    noise = [
        torch.randn(1, 16, *shape, generator=torch.Generator().manual_seed(100 + i))
        for i in range(len(PROMPTS))
    ]

    def samples(timestep: float, cfg: bool = False) -> list[dict]:
        pairs = [(noise[0], prompts[0]), (noise[0], negative)] if cfg else list(zip(noise, prompts))
        return [
            {
                "hidden_states": x.to("cuda", torch.bfloat16),
                "timestep": torch.tensor([timestep], device="cuda"),
                "encoder_hidden_states": text,
                "return_dict": False,
            }
            for x, text in pairs
        ]

    parts = args.parts.split(",")
    result: dict = {"size": args.size, "tokens": shape[0] * shape[1] * shape[2] // 4}
    result |= {"per_sample": per_sample, "lora": args.lora}
    result |= {"check": [], "gradient": {}, "time": {}}

    if "check" in parts:
        for backend in BACKENDS:
            for on in (False, True):
                for cfg in (False, True):
                    with switch(transformer, backend, on, per_sample):
                        reports = [
                            check_batch_invariance(transformer, samples(float(timestep), cfg))
                            for timestep in args.timesteps.split(",")
                        ]
                    row = {"backend": backend, "switch": on, "layout": "cfg" if cfg else "batch4"}
                    row |= check_row(reports)
                    result["check"].append(row)
                    result["environment"] = reports[-1].environment
                    print(json.dumps(row), flush=True)

    trainable = [p for n, p in transformer.named_parameters() if "lora_" in n]
    if not trainable:  # without an adapter, train a comparable set of base weights
        trainable = [
            p for n, p in transformer.named_parameters() if n.endswith("attn1.to_q.weight")
        ]
    for parameter in trainable:
        parameter.requires_grad_(True)
    transformer.enable_gradient_checkpointing()

    def step(batch: dict) -> list[torch.Tensor]:
        with torch.enable_grad():
            loss = transformer(**batch)[0].float().square().mean()
            return list(torch.autograd.grad(loss, trainable))

    single, batch4 = samples(818.0)[0], stack_samples(samples(818.0))
    if "gradient" in parts:
        for backend in BACKENDS:
            with switch(transformer, backend, True, per_sample):
                first = step(single)
                again = [step(single) for _ in range(3)]
            same = sum(bits_equal(a, b) for run in again for a, b in zip(run, first))
            worst = max(
                float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
                for run in again
                for a, b in zip(run, first)
            )
            row = {"equal": same, "total": 3 * len(first), "max_relative_error": worst}
            result["gradient"][backend] = row
            print(backend, "gradient", json.dumps(row), flush=True)

    if "time" in parts:
        for backend in BACKENDS:
            for name, batch in (("batch1", single), ("batch4", batch4)):
                for on in (False, True, True, False):  # ABBA order cancels a slow drift
                    key = f"{backend}/{name}/{'switch' if on else 'stock'}"
                    with switch(transformer, backend, on, per_sample):
                        with torch.no_grad():
                            forward = seconds(lambda: transformer(**batch), args.repeats)
                        train = seconds(lambda: step(batch), max(3, args.repeats // 2))
                    result["time"].setdefault(key, []).append({"forward": forward, "train": train})
            for name in ("batch1", "batch4"):
                for kind in ("forward", "train"):
                    stock, switched = (
                        statistics.mean(
                            r[kind]["median"] for r in result["time"][f"{backend}/{name}/{arm}"]
                        )
                        for arm in ("stock", "switch")
                    )
                    print(
                        f"{backend} {name} {kind}: stock {stock * 1e3:.1f} ms, "
                        f"switch {switched * 1e3:.1f} ms, ratio {switched / stock:.4f}",
                        flush=True,
                    )

    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.output.write_text(json.dumps(result, indent=1))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
