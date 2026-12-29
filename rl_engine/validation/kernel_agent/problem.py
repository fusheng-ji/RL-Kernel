# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The ``qk_norm_split_rope`` signature: parameter sets, pinned arithmetic and test inputs.

Two references, never mixed:

* the **golden** (``golden.py``): FP64 statistics, FP32 result.
  Accuracy is measured against it, under the WS1 tolerances;
* the **pinned arithmetic** (:func:`pinned_forward`): the eager PyTorch expression the model
  runs today. It defines the bits a trajectory replay has to reproduce. It is not a measure of
  quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.validation.kernel_agent.hostkernel import lane_sum

TENSOR_INPUTS = ("q", "k", "weight_q", "weight_k", "cos", "sin", "grad_q_out", "grad_k_out")
FORWARD_OUTPUTS = ("q_out", "k_out")
BACKWARD_OUTPUTS = ("grad_q", "grad_k", "grad_weight_q", "grad_weight_k")


@dataclass(frozen=True)
class Profile:
    """One instance of the signature. ``norm_width`` is D (per head) or H * D (projection)."""

    name: str
    heads: int
    head_dim: int
    norm_width: int
    pairs: int
    table_heads: int
    round_cross: bool
    eps: float
    evidence: str

    def scalars(self) -> dict[str, Any]:
        return {"eps": self.eps, "round_cross": self.round_cross}


PROFILES = {
    p.name: p
    for p in (
        Profile(
            "h3_h56_d128_r48", 56, 128, 128, 48, 1, True, 1e-5,
            "MiniMax-H3 attention (per-head norm, 96 of 128 channels rotated); operator and "
            "full-model trajectory evidence",
        ),
        Profile(
            "ltx_video_h32_d128_r64", 32, 128, 4096, 64, 32, False, 1e-6,
            "LTX-2.5 video attention, widths of the released checkpoint; operator evidence "
            "only, no LTX trajectory",
        ),
        Profile(
            "ltx_audio_h32_d64_r32", 32, 64, 2048, 32, 32, False, 1e-6,
            "LTX-2.5 audio attention, same limits as the video profile",
        ),
    )
}  # fmt: skip


# --- pinned arithmetic ------------------------------------------------------------------------


def pinned_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``nn.RMSNorm`` on rows of ``len(weight)``; on CPU the CUDA kernel's order, spelled out."""

    rows = x.flatten(-2).unflatten(-1, (-1, weight.shape[0]))
    if x.is_cuda:
        y = torch.nn.functional.rms_norm(rows, (weight.shape[0],), weight, eps)
    else:
        rows = rows.float()
        mean_square = lane_sum(rows * rows) / weight.shape[0]
        rstd = torch.rsqrt(mean_square + eps)[..., None]
        y = (weight.float() * (rstd * rows)).to(x.dtype)
    return y.reshape(x.shape)


def pinned_forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    """The eager model expression, in the activation dtype."""

    c, s = cos.to(q.dtype)[None], sin.to(q.dtype)[None]
    r = cos.shape[-1]
    out = []
    for x, w in ((q, weight_q), (k, weight_k)):
        y = pinned_norm(x, w, eps)
        low, high, tail = y[..., :r], y[..., r : 2 * r], y[..., 2 * r :]
        if round_cross:  # x * cos + rotate_half(x) * sin
            parts = (low * c + (-high) * s, high * c + low * s, tail)
        else:  # (x * cos).addcmul(sin, rotate_half(x))
            parts = (torch.addcmul(low * c, -s, high), torch.addcmul(high * c, s, low), tail)
        out.append(torch.cat(parts, dim=-1))
    return tuple(out)


# --- inputs -----------------------------------------------------------------------------------


def make_inputs(profile: Profile, batch: int, seq: int, seed: int) -> dict[str, torch.Tensor]:
    """CPU inputs of one request batch; row scales vary over about two decades."""

    g = torch.Generator().manual_seed(seed)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    h, d = profile.heads, profile.head_dim
    angle = normal(seq, profile.table_heads, profile.pairs) * 20
    out = {
        "weight_q": 1 + 0.2 * normal(profile.norm_width),
        "weight_k": 1 + 0.2 * normal(profile.norm_width),
        "cos": angle.cos(),
        "sin": angle.sin(),
    }
    for name in ("q", "k", "grad_q_out", "grad_k_out"):
        out[name] = normal(batch, seq, h, d) * torch.exp(normal(batch, seq, 1, 1))
    return {
        n: t if n in ("cos", "sin") else t.to(torch.bfloat16).contiguous() for n, t in out.items()
    }


def select(inputs, *, rows=None, tokens=None) -> dict[str, torch.Tensor]:
    """The same requests restricted to batch ``rows`` and/or a ``tokens`` slice."""

    out = {}
    for name, t in inputs.items():
        if name in ("cos", "sin"):
            t = t if tokens is None else t[tokens]
        elif not name.startswith("weight"):
            t = t if rows is None else t[rows]
            t = t if tokens is None else t[:, tokens]
        out[name] = t.contiguous().clone()
    return out


__all__ = [
    "BACKWARD_OUTPUTS",
    "FORWARD_OUTPUTS",
    "PROFILES",
    "TENSOR_INPUTS",
    "Profile",
    "make_inputs",
    "pinned_forward",
    "pinned_norm",
    "select",
]
