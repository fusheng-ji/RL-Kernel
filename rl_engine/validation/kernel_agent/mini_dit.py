# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""A small joint video + audio DiT as a trajectory target for the kernel gate.

Random weights, two blocks, BF16 activations, FP32 attention and an Euler flow sampler over
two sigma grids. The fused QK-norm + RoPE slot is the only operator that changes between the
reference and a candidate. This is a synthetic fixture: it shows that the replay stage works,
and it is not evidence about H3, LTX-2.5 or any other checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch

from rl_engine.contracts.trajectory.digest import json_sha256
from rl_engine.validation.kernel_agent import problem as pb

CHANNELS = {"video": 16, "audio": 8}


class MiniDiTAdapter:
    """``DenoisingAdapter``; ``batched`` runs the request as row 1 beside another request."""

    streams = ("video", "audio")
    boundaries = ("velocity", "latent")
    state_boundary = "latent"
    rng_kind = "none"

    def __init__(self, target: MiniDiT, op: Any, layout: str) -> None:
        self.target, self.op, self.layout = target, op, layout
        self._witness: dict[str, str] = {}

    def describe_model(self) -> Mapping[str, Any]:
        return self.target.identity

    def describe_solver(self) -> Mapping[str, Any]:
        return {"family": "flow_euler_ode", "num_steps": self.target.num_steps}

    def sigma_grids(self) -> Mapping[str, list[float]]:
        n = self.target.num_steps
        grid = [1 - i / n for i in range(n + 1)]
        return {"video": [3 * s / (1 + 2 * s) for s in grid], "audio": grid}

    def initial_state(self) -> Mapping[str, Any]:
        return {s: self.target.noise[s].clone() for s in self.streams}

    def initial_solver_state(self) -> Mapping[str, Any]:
        return {}

    def draw(self, index: int) -> Mapping[str, Any]:
        return {}

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self._witness)

    def step(self, index, state, draws, solver_state):
        t = self.target
        grids = self.sigma_grids()
        state = {s: state[s].to(t.device) for s in self.streams}
        batch = {
            s: x if self.layout == "single" else torch.cat([t.other[s], x])
            for s, x in state.items()
        }
        with torch.no_grad():
            velocity = t.velocity(batch, {s: grids[s][index] for s in self.streams}, self.op)
        velocity = {s: v[-1:] for s, v in velocity.items()}
        latent = {
            s: state[s] + (grids[s][index + 1] - grids[s][index]) * velocity[s]
            for s in self.streams
        }
        self._witness = {**t.base_dispatch(self.layout), t.slot: self.op.dispatch()}
        return {"velocity": velocity, "latent": latent}, {}


class MiniDiT:
    """The target: model, request and adapter factory."""

    slot = "qk_norm_split_rope"
    layouts = ("single", "batched")

    def __init__(
        self, device: str, profile: pb.Profile, seed: int, num_steps: int, tokens: dict[str, int]
    ) -> None:
        self.device, self.profile, self.num_steps = torch.device(device), profile, num_steps
        self.name = f"mini_dit.{profile.name}"
        self.tokens = tokens
        g = torch.Generator().manual_seed(seed)
        width = profile.heads * profile.head_dim

        def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
            return torch.randn(*shape, generator=g) * scale

        w = {f"in.{s}": normal(c, width) for s, c in CHANNELS.items()}
        w.update({f"out.{s}": normal(width, c, scale=1 / width) for s, c in CHANNELS.items()})
        for b in range(2):
            for n in "qkvo":
                w[f"{b}.{n}"] = normal(width, width, scale=width**-0.5)
            for n in "qk":
                w[f"{b}.norm_{n}"] = 1 + normal(profile.norm_width, scale=0.2)
        self.weights = {n: t.to(self.device, torch.bfloat16) for n, t in w.items()}
        angle = normal(sum(tokens.values()), profile.table_heads, profile.pairs, scale=20.0)
        self.cos, self.sin = angle.cos().to(self.device), angle.sin().to(self.device)
        shapes = {s: (1, tokens[s], CHANNELS[s]) for s in CHANNELS}
        self.noise = {s: normal(*shape).to(self.device) for s, shape in shapes.items()}
        self.other = {s: normal(*shape).to(self.device) for s, shape in shapes.items()}
        self.identity = {
            "name": self.name,
            "synthetic": True,
            "sha256": json_sha256([seed, num_steps, tokens, profile.heads, profile.norm_width]),
        }

    def base_dispatch(self, layout: str) -> dict[str, str]:
        return {"layout": layout, "other_operators": f"torch_{self.device.type}"}

    def adapter(self, op: Any, layout: str) -> MiniDiTAdapter:
        return MiniDiTAdapter(self, op, layout)

    def velocity(self, latents, sigma, op) -> dict[str, torch.Tensor]:
        p, w = self.profile, self.weights
        parts = [latents[s].bfloat16() @ w[f"in.{s}"] + sigma[s] for s in CHANNELS]
        h = torch.cat(parts, dim=1)
        for b in range(2):
            x = torch.nn.functional.layer_norm(h.float(), h.shape[-1:]).bfloat16()
            q, k, v = ((x @ w[f"{b}.{n}"]).unflatten(-1, (p.heads, p.head_dim)) for n in "qkv")
            q, k = op.forward(
                q=q, k=k, weight_q=w[f"{b}.norm_q"], weight_k=w[f"{b}.norm_k"],
                cos=self.cos, sin=self.sin, **p.scalars(),
            )  # fmt: skip
            q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))
            att = torch.softmax(q @ k.transpose(-1, -2) / p.head_dim**0.5, dim=-1) @ v
            h = h + att.transpose(1, 2).flatten(-2).bfloat16() @ w[f"{b}.o"]
        cuts = list(self.tokens.values())
        return {
            s: (part.float() @ w[f"out.{s}"].float()) for s, part in zip(CHANNELS, h.split(cuts, 1))
        }


def mini_dit(
    device: str,
    profile: str = "h3_h56_d128_r48",
    seed: int = 0,
    num_steps: int = 8,
    heads: int | None = None,
    video_tokens: int = 20,
    audio_tokens: int = 12,
) -> MiniDiT:
    """``heads`` may shrink a per-head-norm profile; a projection norm fixes the head count."""

    p = pb.PROFILES[profile]
    if heads is not None:
        if p.norm_width != p.head_dim:
            raise ValueError("heads is fixed when the norm spans the projection")
        p = replace(p, heads=heads)
    return MiniDiT(device, p, seed, num_steps, {"video": video_tokens, "audio": audio_tokens})


__all__ = ["MiniDiT", "MiniDiTAdapter", "mini_dit"]
