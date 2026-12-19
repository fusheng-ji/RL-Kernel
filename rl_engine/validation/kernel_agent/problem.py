# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The ``qk_norm_split_rope`` signature: parameter sets, pinned arithmetic and test inputs.

Two references, never mixed:

* the **golden** (``tasks/qk_norm_split_rope/reference.py``): FP64 statistics, FP32 result.
  Accuracy is measured against it, under the WS1 tolerances;
* the **pinned arithmetic** (:func:`pinned_forward`): the eager PyTorch expression the model
  runs today. It defines the bits a trajectory replay has to reproduce. It is not a measure of
  quality.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

TASK_DIR = Path(__file__).parent / "tasks" / "qk_norm_split_rope"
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
            "LTX-2.5 video attention as in the public LTX-2 code; widths are code defaults, the "
            "gated 2.5 header was not read; operator evidence only, no LTX trajectory",
        ),
        Profile(
            "ltx_audio_h32_d64_r32", 32, 64, 2048, 32, 32, False, 1e-6,
            "LTX-2.5 audio attention, same source and same limits as the video profile",
        ),
    )
}  # fmt: skip


def _load_reference() -> Any:
    spec = importlib.util.spec_from_file_location("_qk_rope_golden", TASK_DIR / "reference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


golden = _load_reference()


# --- pinned arithmetic ------------------------------------------------------------------------


def _halves(acc: torch.Tensor) -> torch.Tensor:
    while acc.shape[-1] > 1:
        acc = acc.unflatten(-1, (2, -1))
        acc = acc[..., 0, :] + acc[..., 1, :]
    return acc[..., 0]


def tree_mean_square(rows: torch.Tensor) -> torch.Tensor:
    """``sum(x^2) / N`` in FP32 in the order of PyTorch's CUDA RMSNorm kernel.

    128 lanes take 4-element vectors round-robin and add in order; then lanes fold by halves
    within each group of 32 (16, 8, 4, 2, 1), then the groups fold by halves.
    """

    n = rows.shape[-1]
    lanes = min(128, n // 4)
    if lanes % 32 or n % (4 * lanes):
        raise ValueError(f"unsupported norm width {n}")
    x = rows.float().unflatten(-1, (n // (4 * lanes), lanes, 4))
    acc = torch.zeros_like(x[..., 0, :, 0])
    for i in range(x.shape[-3]):
        for e in range(4):
            acc = acc + x[..., i, :, e] * x[..., i, :, e]
    return _halves(_halves(acc.unflatten(-1, (lanes // 32, 32)))) / n


def pinned_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``nn.RMSNorm`` on rows of ``len(weight)``; on CPU the CUDA kernel's order, spelled out."""

    rows = x.flatten(-2).unflatten(-1, (-1, weight.shape[0]))
    if x.is_cuda:
        y = torch.nn.functional.rms_norm(rows, (weight.shape[0],), weight, eps)
    else:
        rstd = torch.rsqrt(tree_mean_square(rows) + eps)[..., None]
        y = (weight.float() * (rstd * rows.float())).to(x.dtype)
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
    "TASK_DIR",
    "TENSOR_INPUTS",
    "Profile",
    "golden",
    "make_inputs",
    "pinned_forward",
    "pinned_norm",
    "select",
    "tree_mean_square",
]
