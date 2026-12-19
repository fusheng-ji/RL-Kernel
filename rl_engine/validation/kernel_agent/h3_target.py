# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The full MiniMax-H3 transformer as a trajectory target for the kernel gate.

Real checkpoint, all 50 blocks, synthetic packed requests (video and audio) over the H3
reference sigma grids, through the live adapter of the shared trajectory contract. The
reference is the RL-Kernel ``candidate`` arm as it is today: ``h3_qk_rmsnorm_d128`` followed by
``h3_mm_rope_3axis_partial``. A candidate replaces these two operators in every block and
nothing else. Both sides run in the same batch layout. The layouts are not compared with each
other: on SM100 other rows of this arm are not layout invariant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from rl_engine.reference.minimax_h3.qk_rmsnorm import H3_QK_NORM_EPS
from rl_engine.validation.trajectory.adapters.h3_live import (
    H3LiveAdapter,
    checkpoint_identity,
    h3_sigma_grids,
)

PAIRS = 48


class FusedSlot:
    """Presents one fused forward as the block graph's four nodes (norm q, k, rope q, k).

    The norm nodes only hand their input on; the first rope node runs the kernel and keeps the
    key for the second. Inference only: the fused backward is judged at the operator stage.
    """

    def __init__(self, op: Any) -> None:
        self.op = op
        self.pending: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.ready: list[tuple[torch.Tensor, torch.Tensor]] = []

    def norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        self.pending.append((x, weight))
        return x

    def rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if not self.ready:
            (q, weight_q), (k, weight_k) = self.pending
            self.pending = []
            halves = [(t[:, :PAIRS], t[:, PAIRS:]) for t in (cos, sin)]
            if not all(torch.equal(a, b) for a, b in halves):
                raise ValueError("the H3 rotary tables are expected to repeat their first half")
            q_out, k_out = self.op.forward(
                q=q.contiguous(),
                k=k.contiguous(),
                weight_q=weight_q.contiguous(),
                weight_k=weight_k.contiguous(),
                cos=halves[0][0][:, None].contiguous(),
                sin=halves[1][0][:, None].contiguous(),
                eps=H3_QK_NORM_EPS,
                round_cross=True,
            )
            self.ready = [(q, q_out), (k, k_out)]
        source, out = self.ready.pop(0)
        if source is not x:
            raise ValueError("the block graph no longer runs rope_q before rope_k")
        return out


class _Node:
    def __init__(self, call: Any) -> None:
        self.call = call

    def __call__(self, *args: Any) -> torch.Tensor:
        return self.call(*args)


class H3GateAdapter(H3LiveAdapter):
    """The live adapter with the slot bound to ``op`` (``op.module is None``: today's rows)."""

    def __init__(self, target: H3Target, op: Any, layout: str) -> None:
        self.op, self.target = op, target
        super().__init__(
            target.model,
            target.base,
            target.noise,
            model_identity=target.identity,
            sigma_grids=target.grids,
            layout=layout,
            execution="candidate",
        )
        if op is not None and op.module is not None:
            slot = FusedSlot(op)
            assert self._ops is not None  # the candidate arm always builds them
            self._ops.qk_norm, self._ops.rope = _Node(slot.norm), _Node(slot.rope)

    def step(self, index, state, draws, solver_state):
        result = super().step(index, state, draws, solver_state)
        self._witness = {
            **self.target.fixed_rows(self._witness, self.layout),
            self.target.slot: self.op.dispatch(),
        }
        return result


class H3Target:
    name = "minimax_h3"
    slot = "qk_norm_split_rope"
    layouts = ("single", "batched")

    def __init__(self, checkpoint: str, seed: int, num_steps: int, latent: int) -> None:
        from diffusers import MiniMaxH3Transformer3DModel

        from rl_engine.validation.models.h3_cases import h3_fl2va_layout

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.num_steps = num_steps
        self.model = (
            MiniMaxH3Transformer3DModel.from_pretrained(
                str(Path(checkpoint) / "transformer"),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .to("cuda")
            .eval()
        )
        layout = h3_fl2va_layout(
            num_text_tokens=16,
            num_latent_frames=2,
            latent_height=latent,
            latent_width=latent,
            num_audio_latents=8,
            device="cuda",
        )
        tags = layout["token_tags"]
        rows = {tag: (tags == tag).nonzero().flatten() for tag in (0, 1, 2)}
        g = torch.Generator().manual_seed(seed)

        def normal(count: int, width: int) -> torch.Tensor:
            return torch.randn(1, count, width, generator=g).cuda()

        self.noise = {"video": normal(len(rows[0]), 96), "audio": normal(len(rows[2]), 32)}
        self.base = {
            **layout,
            "encoder_hidden_states": normal(len(rows[1]), 5120),
            "video_indices": rows[0],
            "text_indices": rows[1],
            "audio_indices": rows[2],
            "return_dict": False,
        }
        self.tokens = int(tags.numel())
        self.identity = {**checkpoint_identity(checkpoint), "seed": seed, "tokens": self.tokens}
        self.grids = h3_sigma_grids(num_steps, {"video": 12.0, "audio": 3.0})

    @staticmethod
    def fixed_rows(witness: dict[str, str], layout: str) -> dict[str, str]:
        """The dispatch of everything but the slot."""

        slot = ("backend.qk_norm", "backend.rope")
        return {"layout": layout, **{k: v for k, v in witness.items() if k not in slot}}

    def base_dispatch(self, layout: str) -> dict[str, str]:
        adapter = H3GateAdapter(self, None, layout)
        return self.fixed_rows(adapter.declared_dispatch, layout)

    def adapter(self, op: Any, layout: str) -> H3GateAdapter:
        return H3GateAdapter(self, op, layout)


def h3(
    device: str, checkpoint: str, seed: int = 0, num_steps: int = 30, latent: int = 16
) -> H3Target:
    if device != "cuda":
        raise ValueError("the H3 target needs a GPU")
    return H3Target(checkpoint, seed, num_steps, latent)


__all__ = ["FusedSlot", "H3GateAdapter", "H3Target", "h3"]
