# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Time full Wan training steps with and without attention output reuse.

One step is the VeRL-Omni DanceGRPO update that row 03(a) times (FSDP1, BF16
compute, LoRA with FP32 masters, gradient checkpointing, classifier-free guidance)
plus gradient clipping and AdamW. All arms share one process and alternate. Before
timing, the runner checks that reuse leaves every gradient and every updated weight
bitwise unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from rl_engine.backends.cuda.attention.attention_reuse import (
    AttentionOutputReuse,
    checkpointable_core,
)
from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
from rl_engine.backends.cuda.model_specific.wan.fa4_attention import LEGAL_HEADS, WanAttentionFA4
from rl_engine.models.wan import require_fixture
from rl_engine.validation.models.native_reference import environment
from tools.validation.models.wan_native_reference import encode, training_model

GIB = 2**30


class Arm:
    """One attention path. Without cores it is Diffusers' native attention on cuDNN."""

    def __init__(self, heads, self_core=None, cross_core=None, reuse=None):
        self.self_attention = self_core and strict_attention(self_core, heads)
        self.cross_attention = cross_core and strict_attention(cross_core, heads)
        self.reuse = reuse


def strict_attention(core, heads):
    if heads in LEGAL_HEADS:
        return WanAttentionFA4(core=core)
    # The Wan wrapper stops at 24 heads. The 14B models have 40, which the shared core accepts.
    scale = 1.0 / math.sqrt(128)

    def attention(q, k, v):
        q, k, v = (t.contiguous() for t in (q, k, v))
        return core.forward_bshd_with_lse(q, k, v, causal=False, scale=scale).out

    return attention


class Trainer:
    def __init__(self, root: Path, latent: tuple[int, int, int], rank: int, lr: float):
        from diffusers import WanTransformer3DModel
        from diffusers.models.transformers import transformer_wan
        from omegaconf import OmegaConf
        from verl_omni.pipelines.wan22_dance_grpo import Wan22DanceGRPO
        from verl_omni.trainer.diffusion.diffusion_algos import FlowGRPOLoss
        from verl_omni.workers.engine.fsdp.diffusers_impl import _cast_loaded_diffusers_module

        self.adapter, self.loss = Wan22DanceGRPO, FlowGRPOLoss
        fixture = require_fixture("wan13-long", "wan2.1-t2v-1.3b")
        _, prompts = encode(root, fixture)
        torch.cuda.empty_cache()
        # Importing vLLM turns cuDNN attention off for the whole process. The native arm must
        # use it, because PyTorch's other attention kernels are slower on these shapes.
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)
        self.config = OmegaConf.create(
            {
                "local_path": str(root),
                "pipeline": {"num_inference_steps": 10, "shift": 5.0, "true_cfg_scale": 5.0},
                "algo": {"noise_level": 1.2, "sde_type": "dance_sde"},
                "diffusion_loss": {"clip_ratio": 0.0001, "adv_clip_max": 5.0},
            }
        )
        model = WanTransformer3DModel.from_pretrained(
            str(root), subfolder="transformer", torch_dtype=torch.bfloat16
        )
        _cast_loaded_diffusers_module(model, torch.bfloat16, preserve_fp32_modules=False)
        model.set_attention_backend("native")
        self.heads, self.blocks = model.config.num_attention_heads, model.config.num_layers
        extra = model.config.in_channels - model.config.out_channels
        torch.manual_seed(0)
        self.model = training_model(model.cuda(), rank)
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]
        self.lr = lr
        self.reset_optimizer()

        self.arm = Arm(self.heads)
        native = transformer_wan.dispatch_attention_fn

        def dispatch(query, key, value, **kwargs):
            arm = self.arm
            is_self = key.size(1) == query.size(1)
            attention = arm.self_attention if is_self else arm.cross_attention
            if attention is None:
                return native(query, key, value, **kwargs)
            return attention(query, key, value)

        transformer_wan.dispatch_attention_fn = dispatch

        rng = torch.Generator("cuda").manual_seed(fixture["seeds"]["data"])
        frames, height, width = latent
        self.scheduler = Wan22DanceGRPO.build_scheduler(self.config)
        self.x = torch.randn(1, 16, frames, height, width, device="cuda", generator=rng)
        self.t = self.scheduler.timesteps[0]
        # Image-to-video checkpoints take extra condition channels next to the latent.
        condition = torch.randn(1, extra, frames, height, width, device="cuda", generator=rng)
        self.inputs = Wan22DanceGRPO.prepare_model_inputs(
            module=model,
            model_config=self.config,
            latents=torch.cat((self.x, condition), dim=1).bfloat16()[:, None],
            timesteps=self.t.reshape(1, 1),
            prompt_embeds=prompts[0],
            negative_prompt_embeds=prompts[1],
            prompt_embeds_mask=None,
            negative_prompt_embeds_mask=None,
            micro_batch=None,
            step=0,
        )
        # Score an action that the current policy samples at the first denoising step.
        self.action = self.x
        with torch.no_grad():
            _, mean, std, _ = self.score()
        self.action = mean + std * torch.randn(self.x.shape, device="cuda", generator=rng)

    def reset_optimizer(self):
        self.optimizer = torch.optim.AdamW(self.parameters, lr=self.lr)

    def use(self, arm: Arm):
        self.arm = arm
        function = arm.reuse and arm.reuse.checkpoint
        self.model.module.enable_gradient_checkpointing(function)

    def score(self):
        fixed = {
            "all_latents": torch.stack((self.x, self.action), dim=1),
            "all_timesteps": self.t.reshape(1, 1),
        }
        return self.adapter.forward_and_sample_previous_step(
            self.model, self.scheduler, self.config, *self.inputs, fixed, 0
        )

    def step(self, record=None):
        log_prob, *_ = self.score()
        loss, _ = self.loss.compute_loss(
            old_log_prob=log_prob.detach(),
            log_prob=log_prob,
            advantages=torch.ones_like(log_prob),
            config=self.config,
        )
        loss.backward()
        if record is not None:
            record.append([p.grad.detach().cpu() for p in self.parameters])
        self.model.clip_grad_norm_(1.0)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Raw bits, so -0.0 differs from 0.0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def check_bits(trainer: Trainer, arms: dict[str, Arm], steps: int) -> dict:
    """Run the same updates per arm from the same weights and compare every bit."""
    initial = [p.detach().clone() for p in trainer.parameters]
    history: dict[str, list] = {}
    for name in ("fa4", "fa4_reuse", "fa4_repeat"):
        with torch.no_grad():
            for p, value in zip(trainer.parameters, initial, strict=True):
                p.copy_(value)
        trainer.reset_optimizer()
        trainer.use(arms[name.replace("_repeat", "")])
        grads: list = []
        for _ in range(steps):
            trainer.step(grads)
        history[name] = [*grads, [p.detach().cpu() for p in trainer.parameters]]

    def equal(name):
        pairs = zip(history["fa4"], history[name], strict=True)
        return [[same_bits(a, b) for a, b in zip(*pair, strict=True)] for pair in pairs]

    result = {
        "updates": steps,
        "tensors": len(trainer.parameters),
        "values": sum(p.numel() for p in trainer.parameters),
        "nonzero_gradient_values": [
            sum(int(g.count_nonzero()) for g in grads) for grads in history["fa4"][:-1]
        ],
        "weights_changed": not all(
            same_bits(a.cpu(), b) for a, b in zip(initial, history["fa4"][-1], strict=True)
        ),
    }
    for name in ("fa4_reuse", "fa4_repeat"):
        # One entry per update for the gradients, then one for the final weights.
        result[f"{name}_equal_tensors"] = [sum(row) for row in equal(name)]
    return result


def measure(trainer: Trainer, arms: dict[str, Arm], warmup: int, repeats: int) -> dict:
    times: dict[str, list[float]] = {name: [] for name in arms}
    peaks = dict.fromkeys(arms, 0)
    order = list(arms)
    for index in range(warmup + repeats):
        for name in order:
            trainer.use(arms[name])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            trainer.step()
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            if index >= warmup:
                times[name].append(elapsed)
                peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated())
        order.reverse()
    medians = {name: median(values) for name, values in times.items()}
    paired = [1 - b / a for a, b in zip(times["fa4"], times["fa4_reuse"], strict=True)]
    return {
        "warmup": warmup,
        "repeats": repeats,
        "step_ms": times,
        "median_ms": medians,
        "saving_percent": 100 * (1 - medians["fa4_reuse"] / medians["fa4"]),
        "paired_saving_percent": [100 * value for value in paired],
        "reuse_versus_native": medians["fa4_reuse"] / medians["native"],
        "fa4_versus_native": medians["fa4"] / medians["native"],
        "peak_gib": {name: value / GIB for name, value in peaks.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Diffusers snapshot")
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-gib", type=float, default=64.0, help="limit for kept outputs")
    parser.add_argument("--check-updates", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    torch.distributed.init_process_group(
        "nccl", store=torch.distributed.HashStore(), rank=0, world_size=1
    )
    latent = ((args.frames - 1) // 4 + 1, args.height // 8, args.width // 8)
    trainer = Trainer(args.model, latent, args.rank, args.lr)
    reuse = AttentionOutputReuse(max_bytes=int(args.max_gib * GIB))
    plain = StrictFlashAttention4Core()
    arms = {
        "native": Arm(trainer.heads),
        "fa4": Arm(trainer.heads, plain, plain),
        # Cross-attention outputs are as large but cheap to recompute, so they are not kept.
        "fa4_reuse": Arm(trainer.heads, checkpointable_core(), plain, reuse),
    }
    report = {
        "model": args.model.name,
        "pixels": [args.frames, args.height, args.width],
        "tokens": latent[0] * latent[1] * latent[2] // 4,
        "blocks": trainer.blocks,
        "heads": trainer.heads,
        "lora_rank": args.rank,
        "max_gib": args.max_gib,
        **environment(packages=("torch", "diffusers", "peft", "vllm"), sources=("verl_omni",)),
        "fa4": [plain.api_source, plain.package_version],
        "bits": check_bits(trainer, arms, args.check_updates),
    }
    print(json.dumps(report["bits"]), flush=True)
    reuse.kept = reuse.recomputed = 0
    report["timing"] = measure(trainer, arms, args.warmup, args.repeats)
    steps = args.warmup + args.repeats
    report["reuse"] = {
        "kept_per_step": reuse.kept / steps,
        "recomputed_per_step": reuse.recomputed / steps,
        "kept_gib_per_step": reuse.peak_bytes / GIB,
        "mib_per_block_call": reuse.peak_bytes / 2**20 * steps / max(reuse.kept, 1),
        "live_bytes_after": reuse.live_bytes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {k: v for k, v in report["timing"].items() if k != "step_ms"}
    print(json.dumps({**summary, **report["reuse"]}, indent=1), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
