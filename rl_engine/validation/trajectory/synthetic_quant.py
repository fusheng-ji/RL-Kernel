# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""A small quantized denoising flow, for the FP8 record/replay checks (N3).

:class:`SyntheticQuantFlow` is a :class:`~rl_engine.validation.trajectory.replay.DenoisingAdapter`
whose velocity comes from two transformer-shaped blocks of
:class:`~rl_engine.validation.trajectory.quant_linear.QuantizedLinear`, so a whole
trajectory can be captured and replayed on the CPU before any of this touches a real
model. Its widths are multiples of 128, which the block-scaled format requires and the
8/16-wide :class:`~rl_engine.validation.trajectory.synthetic.SyntheticAVFlow` does not
provide.

The point of the adapter is the batch around the sample. The trajectory state holds the
sample only; every step builds the batch the rollout actually ran — the sample at row
``sample`` of ``batch`` samples, with ``neighbours`` rows beside it — runs the blocks on
all of it and slices the sample back out. A replay may use a different batch, different
neighbours or none at all; what it may not do is change the sample's own numbers.

``op_factory`` chooses the linear: the golden by default, or
:class:`~rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear.Fp8DitLinear` on a GPU.

``scheme="group"`` is the kernel's own recipe (one scale per token and 128 channels) and is
batch-invariant by construction. ``scheme="per_tensor"`` is the control: one scale for the
whole batch, so a loud neighbour moves every token. Recording repairs the control, which is
what the N3 property is about.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import Tensor, nn

from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import (
    BLOCK,
    Fp8DitLinearOp,
    per_tensor_scales,
)
from rl_engine.validation.trajectory.quant_linear import QuantizedLinear, set_store
from rl_engine.validation.trajectory.quant_record import QuantScaleStore

SCHEMES = ("group", "per_tensor")
NEIGHBOURS = ("none", "random", "extreme")


class SyntheticQuantFlow(nn.Module):
    """Deterministic CPU adapter whose blocks run in block-scaled FP8."""

    streams: tuple[str, ...] = ("video",)
    boundaries: tuple[str, ...] = ("velocity", "latent")
    state_boundary = "latent"
    rng_kind = "none"

    def __init__(
        self,
        *,
        width: int = 2 * BLOCK,
        tokens: int = 6,
        num_steps: int = 4,
        blocks: int = 2,
        seed: int = 0,
        store: QuantScaleStore | None = None,
        scheme: str = "group",
        neighbours: str = "none",
        batch: int = 1,
        sample: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        op_factory: Callable[[Tensor], Any] = Fp8DitLinearOp.from_dense,
    ) -> None:
        super().__init__()
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        if neighbours not in NEIGHBOURS:
            raise ValueError(f"neighbours must be one of {NEIGHBOURS}")
        if width % BLOCK:
            raise ValueError(f"width must be a multiple of {BLOCK}")
        if not 0 <= sample < batch:
            raise ValueError(f"sample {sample} outside batch {batch}")
        self.width, self.tokens, self.num_steps = width, tokens, num_steps
        self.seed, self.scheme, self.neighbours = seed, scheme, neighbours
        self.batch, self.sample = batch, sample
        self.device, self.dtype = torch.device(device), dtype
        self.store = store
        gen = torch.Generator().manual_seed(1234 + seed)
        scale_fn = per_tensor_scales if scheme == "per_tensor" else None
        self.pairs: list[tuple[QuantizedLinear, QuantizedLinear]] = []
        for index in range(blocks):
            dense = [
                (torch.randn(width, width, generator=gen) / width**0.5).to(dtype).to(self.device)
                for _ in range(2)
            ]
            proj, ff = (
                QuantizedLinear(
                    op_factory(weight),
                    f"block{index}.{leaf}",
                    store=store,
                    scale_fn=scale_fn,
                    mask_saturation=False,
                )
                for leaf, weight in zip(("proj", "ff"), dense)
            )
            self.pairs.append((proj, ff))
        self.blocks = nn.ModuleList([m for pair in self.pairs for m in pair])
        self.position = (torch.randn(tokens, width, generator=gen) * 0.1).to(dtype).to(self.device)
        self._filler = {
            "random": (torch.randn(batch * tokens, width, generator=gen) * 0.5).to(dtype),
            "extreme": torch.full((batch * tokens, width), 3.0e3, dtype=dtype),
            "none": torch.zeros(batch * tokens, width, dtype=dtype),
        }[neighbours].to(self.device)
        self._dispatch: dict[str, str] = {}

    # --- identity -----------------------------------------------------------------

    def describe_model(self) -> Mapping[str, Any]:
        return {
            "family": "synthetic-quant-flow",
            "width": self.width,
            "tokens": self.tokens,
            "blocks": len(self.blocks),
            # The batch the sample sits in is a property of the run, not of the model:
            # it belongs in the artifact's metadata (:meth:`describe_layout`), so that a
            # replay in different company is not rejected as a different model.
            "quantization": {"scheme": self.scheme, "block": BLOCK, "format": "e4m3/ue8m0"},
            "seed": self.seed,
            "dtype": str(self.dtype).removeprefix("torch."),
        }

    def use_store(self, store: QuantScaleStore | None) -> None:
        """Run the next steps against another store (record, replay or off)."""

        self.store = store
        set_store(self, store)

    def describe_layout(self) -> Mapping[str, Any]:
        """The run's batch layout, for ``metadata``."""

        return {"batch": self.batch, "sample": self.sample, "neighbours": self.neighbours}

    def describe_solver(self) -> Mapping[str, Any]:
        return {"name": "euler", "order": 1, "num_steps": self.num_steps}

    def sigma_grids(self) -> Mapping[str, list[float]]:
        grid = [1.0 - index / self.num_steps for index in range(self.num_steps + 1)]
        return {"video": grid}

    def initial_state(self) -> Mapping[str, Any]:
        gen = torch.Generator().manual_seed(99 + self.seed)
        state = torch.randn(self.tokens, self.width, generator=gen).to(self.dtype)
        return {"video": state.to(self.device)}

    def initial_solver_state(self) -> Mapping[str, Any]:
        return {"video_step": torch.zeros((), dtype=torch.int64, device=self.device)}

    def draw(self, index: int) -> Mapping[str, Any]:
        return {}

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self._dispatch)

    # --- the quantized velocity -----------------------------------------------------

    def incoming(self, tensor: Tensor) -> Tensor:
        """A state the contract handed back (it keeps its tensors on the CPU)."""

        return tensor.to(device=self.device, dtype=self.dtype)

    def batched(self, sample: Tensor) -> Tensor:
        """Put the sample's tokens at its row block, with this run's neighbours around."""

        rows = self._filler.clone()
        start = self.sample * self.tokens
        rows[start : start + self.tokens] = sample
        return rows

    def velocity(self, state: Tensor, sigma: float) -> Tensor:
        """The sample's velocity, computed inside the batch the rollout ran."""

        hidden = self.batched(self.incoming(state) + self.position * sigma)
        for proj, ff in self.pairs:
            attn = proj(hidden)
            hidden = hidden + torch.tanh(attn)
            hidden = hidden + torch.tanh(ff(hidden))
        start = self.sample * self.tokens
        self._dispatch = {"velocity": f"fp8_dit_linear.{self.scheme}", "solver": "torch_cpu"}
        return hidden[start : start + self.tokens]

    def step(
        self,
        index: int,
        state: Mapping[str, Any],
        draws: Mapping[str, Any],
        solver_state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Any]]:
        if self.store is not None:
            self.store.at_step(index).set_layout(
                batch=self.batch, rows=self.tokens, sample=self.sample
            )
        grid = self.sigma_grids()["video"]
        sigma, sigma_next = grid[index], grid[index + 1]
        current = self.incoming(state["video"])
        velocity = self.velocity(current, sigma)
        latent = (current.float() + (sigma_next - sigma) * velocity.float()).to(self.dtype)
        outputs = {"velocity": {"video": velocity}, "latent": {"video": latent}}
        return outputs, {"video_step": torch.tensor(index + 1, dtype=torch.int64)}


__all__ = ["NEIGHBOURS", "SCHEMES", "SyntheticQuantFlow"]
