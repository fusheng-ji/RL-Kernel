# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU two-stream flow policy with LoRA weights for the ratio gate and the versioned contract.

Batch-invariant by construction: every product is reduced over ``K`` in ascending order with
element-wise FP32 operations, so a row never depends on its neighbours. Each ``fault`` breaks
one property a real integration can break. Not a model of any real checkpoint.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from rl_engine.contracts.trajectory.policy_record import snapshot_sha256
from rl_engine.validation.trajectory.versioned import PolicySnapshot

FAULTS = (
    "none",
    "layout_dependent",  # a batch of one reduces in another order (cuBLASLt-like selection)
    "perturbed_ulp",  # one velocity element per row moves by one ulp at ``fault_step``
    "perturbed_op",  # one velocity element per row moves by 1e-2 at ``fault_step``
    "hidden_fallback",  # ``fault_step`` runs the other reduction order and the witness says so
    "precision",  # the velocity goes through bf16 and the witness says so
)
NOISE_LEVEL = 0.8
SHAPES = {"video": (6, 8), "audio": (4, 8)}
WIDTH, RANK = 8, 2


def _ordered_matmul(x: torch.Tensor, w: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    ks = range(w.shape[0])
    acc = torch.zeros(*x.shape[:-1], w.shape[1])
    for k in reversed(ks) if reverse else ks:
        acc = acc + x[..., k : k + 1] * w[k]
    return acc


def synthetic_lora(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        f"{s}.{part}": torch.randn(*shape, generator=g) * 0.3
        for s in SHAPES
        for part, shape in (("A", (RANK, WIDTH)), ("B", (WIDTH, RANK)))
    }


class CpsTransition:
    """Flow-matching CPS step; the velocity points to the data. Sums run in one fixed order."""

    family = "flow_cps_sde"

    def describe(self):
        return {"sde_type": "cps", "contract": "synthetic"}

    def noise(self, seed, step, sample_id, stream, shape):
        digest = hashlib.sha256(f"{seed}/{step}/{sample_id}/{stream}".encode()).digest()
        g = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
        return torch.randn(shape, generator=g)

    def std(self, sigmas, index, noise_level):
        sigma_next = torch.tensor(sigmas[index + 1], dtype=torch.float32)
        return float(sigma_next * math.sin(noise_level * math.pi / 2))

    def step(self, sample, velocity, sigmas, index, noise_level, noise):
        sigma, sigma_next = torch.tensor(sigmas[index : index + 2], dtype=torch.float32)
        std = self.std(sigmas, index, noise_level)
        to_data = sample + sigma * velocity
        to_noise = sample - velocity * (1 - sigma)
        mean = to_data * (1 - sigma_next) + to_noise * torch.sqrt(sigma_next**2 - std**2)
        return (mean if noise is None else mean + std * noise), mean

    def log_prob(self, sample, velocity, sigmas, index, noise_level, next_sample):
        _, mean = self.step(sample, velocity, sigmas, index, noise_level, None)
        squares = (-((next_sample - mean) ** 2)).flatten(1)
        return sum(squares.unbind(1), torch.zeros(len(squares))) / squares.shape[1]


class SyntheticLoraPolicy:
    """Deterministic CPU ``FlowPolicy`` that installs LoRA snapshots."""

    streams = ("video", "audio")
    transition = CpsTransition()

    def __init__(
        self, *, num_steps: int = 6, fault: str = "none", fault_step: int = 2, kernel: str = "asc"
    ) -> None:
        if fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r}")
        self.num_steps, self.fault, self.fault_step, self.kernel = (
            num_steps,
            fault,
            fault_step,
            kernel,
        )
        g = torch.Generator().manual_seed(99)
        self.base = {s: torch.randn(WIDTH, WIDTH, generator=g) / WIDTH**0.5 for s in SHAPES}
        self.cross = {s: torch.randn(WIDTH, WIDTH, generator=g) * 0.1 for s in SHAPES}
        self.lora = {k: torch.zeros_like(v) for k, v in synthetic_lora(0).items()}
        self.scale, self.version = 1.0, 0
        self._ran: dict[str, str] = {}

    # --- identity and weights -----------------------------------------------------------

    def base_model(self) -> dict[str, Any]:
        h = hashlib.sha256()
        for s in sorted(SHAPES):
            h.update(self.base[s].numpy().tobytes() + self.cross[s].numpy().tobytes())
        return {"name": "synthetic_lora_flow", "weights_sha256": h.hexdigest()}

    def install(self, snapshot: PolicySnapshot) -> None:
        self.lora = {k: v.clone() for k, v in snapshot.tensors.items()}
        self.scale, self.version = snapshot.scale, snapshot.version

    def policy_witness(self) -> tuple[int, str]:
        return self.version, snapshot_sha256(self.lora, self.scale)

    # --- forward ------------------------------------------------------------------------

    def sigma_grids(self) -> Mapping[str, list[float]]:
        n = self.num_steps
        return {
            "video": [1.0 - i / n for i in range(n + 1)],
            "audio": [(1.0 - i / n) ** 1.5 for i in range(n + 1)],
        }

    def latent_shape(self, stream: str) -> tuple[int, ...]:
        return SHAPES[stream]

    def declared_dispatch(self) -> Mapping[str, str]:
        return {"matmul": self.kernel, "precision.velocity": "torch.float32"}

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self._ran)

    def velocity(
        self, index: int, states: Mapping[str, Any], sample_ids: Sequence[int]
    ) -> Mapping[str, Any]:
        hit = index == self.fault_step
        self._ran = dict(self.declared_dispatch())
        reverse = self.kernel == "desc"
        if self.fault == "layout_dependent" and states["video"].shape[0] == 1:
            reverse = not reverse  # the witness does not know: cuBLASLt does not say either
        if self.fault == "hidden_fallback" and hit:
            reverse, self._ran["matmul"] = not reverse, "reference_fallback"
        grids, out = self.sigma_grids(), {}
        other = {"video": "audio", "audio": "video"}
        for s in self.streams:
            x = states[s]
            low = _ordered_matmul(x, self.lora[f"{s}.A"].t(), reverse)
            y = _ordered_matmul(x, self.base[s], reverse)
            y = y + self.scale * _ordered_matmul(low, self.lora[f"{s}.B"].t(), reverse)
            ctx = states[other[s]][:, :1]  # one token of the other stream
            y = y + _ordered_matmul(ctx, self.cross[s], reverse) + (1.0 - grids[s][index])
            out[s] = y / (1.0 + y.abs())
        if hit and self.fault in ("perturbed_ulp", "perturbed_op"):
            v = out["video"].clone()
            first = v[:, 0, 0]  # of every row, so the fault does not depend on the batch
            v[:, 0, 0] = (
                torch.nextafter(first, torch.full_like(first, 9.0))
                if self.fault == "perturbed_ulp"
                else first + 1e-2
            )
            out["video"] = v
        if self.fault == "precision":
            out = {s: v.bfloat16().float() for s, v in out.items()}
            self._ran["precision.velocity"] = "torch.bfloat16"
        return out
