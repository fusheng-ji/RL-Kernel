# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU two-stream (video + audio) flow fixture for the trajectory contract.

A tiny joint model with cross-stream coupling, per-position embeddings, a two-step
Adams-Bashforth solver (so solver history matters) and an optional SDE noise term (so
random draws matter). Each ``fault`` reproduces one class of real integration bug; the
contract tests assert that every fault is caught. Not a model of any real checkpoint.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import torch

from rl_engine.contracts.trajectory import tiers

FAULTS = (
    "none",
    "step_order",  # step k uses sigma k+1: wrong step / grid indexing
    "sigma_grid",  # declares a different sigma grid (schedule shift)
    "solver_history",  # drops multistep history (restarts AB2 every step)
    "swap_av_positions",  # audio gets the video position table
    "rng_draw",  # draws its own, different noise
    "missing_draw",  # skips the noise term of one step
    "model_hash",  # different weights / adapter identity
    "perturbed_op",  # one ulp-scale perturbation of the velocity at one step
    "hidden_fallback",  # runs a different backend for one step and says so
)


class SyntheticAVFlow:
    """Deterministic CPU adapter implementing ``DenoisingAdapter``."""

    streams = ("video", "audio")
    boundaries: tuple[str, ...] = ("velocity", "latent")
    state_boundary = "latent"

    def __init__(
        self,
        *,
        num_steps: int = 8,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
        stochastic: bool = True,
        fault: str = "none",
        fault_step: int = 3,
        export_correction: bool = False,
    ) -> None:
        if fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r}")
        self.num_steps, self.seed, self.dtype = num_steps, seed, dtype
        self.stochastic, self.fault, self.fault_step = stochastic, fault, fault_step
        self.rng_kind = "materialized" if stochastic else "none"
        self.export_correction = export_correction
        if export_correction:  # the fields a ``corrected`` tier needs, in propagation order
            self.boundaries = ("velocity", tiers.PREV_SAMPLE_MEAN, tiers.NOISE_STD_DEV, "latent")
        g = torch.Generator().manual_seed(1234)
        self.shapes = {"video": (2, 4, 8), "audio": (2, 16)}
        self.w = {
            "video": torch.randn(8, 8, generator=g) / 8**0.5,
            "audio": torch.randn(16, 16, generator=g) / 16**0.5,
        }
        self.cross = {"video": torch.randn(16, 8, generator=g) * 0.1}
        self.cross["audio"] = torch.randn(8, 16, generator=g) * 0.1
        self.pos = {"video": torch.randn(4, 8, generator=g) * 0.1}
        self.pos["audio"] = torch.randn(16, generator=g) * 0.1
        self._last_dispatch: dict[str, str] = {}

    # --- identity ---------------------------------------------------------------------

    def describe_model(self) -> Mapping[str, Any]:
        h = hashlib.sha256()
        for name in sorted(self.w):
            h.update(self.w[name].numpy().tobytes())
        if self.fault == "model_hash":
            h.update(b"other-adapter")
        return {"name": "synthetic_av_flow", "revision": "v1", "weights_sha256": h.hexdigest()}

    def describe_solver(self) -> Mapping[str, Any]:
        return {"family": "adams_bashforth_2", "num_steps": self.num_steps, "sde": self.stochastic}

    def sigma_grids(self) -> Mapping[str, list[float]]:
        n = self.num_steps
        video = [1.0 - i / n for i in range(n + 1)]
        audio = [(1.0 - i / n) ** 1.5 for i in range(n + 1)]
        if self.fault == "sigma_grid":
            video = [v**1.1 for v in video]
        return {"video": video, "audio": audio}

    # --- inputs -----------------------------------------------------------------------

    def initial_state(self) -> Mapping[str, Any]:
        g = torch.Generator().manual_seed(self.seed)
        return {s: torch.randn(*self.shapes[s], generator=g).to(self.dtype) for s in self.streams}

    def initial_solver_state(self) -> Mapping[str, Any]:
        return {
            s + "_prev_velocity": torch.zeros(self.shapes[s], dtype=self.dtype)
            for s in self.streams
        }

    def draw(self, index: int) -> Mapping[str, Any]:
        if not self.stochastic:
            return {}
        seed = self.seed * 100003 + index + 1
        if self.fault == "rng_draw" and index == self.fault_step:
            seed += 7
        g = torch.Generator().manual_seed(seed)
        return {s: torch.randn(*self.shapes[s], generator=g).to(self.dtype) for s in self.streams}

    # --- step -------------------------------------------------------------------------

    def _velocity(self, state: Mapping[str, Any], t: Mapping[str, float]) -> dict[str, Any]:
        v32 = state["video"].float()
        a32 = state["audio"].float()
        pos_audio = self.pos["audio"]
        if self.fault == "swap_av_positions":
            pos_audio = self.pos["video"].reshape(-1)[:16]
        a_ctx = a32 @ self.cross["video"]  # (2, 8)
        v_ctx = v32.mean(dim=1) @ self.cross["audio"]  # (2, 16)
        vel_v = torch.tanh(
            v32 @ self.w["video"] + self.pos["video"] + a_ctx[:, None, :] + t["video"]
        )
        vel_a = torch.tanh(a32 @ self.w["audio"] + pos_audio + v_ctx + t["audio"])
        return {"video": vel_v.to(self.dtype), "audio": vel_a.to(self.dtype)}

    def step(
        self,
        index: int,
        state: Mapping[str, Any],
        draws: Mapping[str, Any],
        solver_state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Any]]:
        grids = self.sigma_grids()
        k = index + 1 if self.fault == "step_order" and index < self.num_steps - 1 else index
        sigma = {s: grids[s][k] for s in self.streams}
        sigma_next = {s: grids[s][index + 1] for s in self.streams}
        velocity = self._velocity(state, sigma)
        if self.fault == "perturbed_op" and index == self.fault_step:
            velocity["video"] = velocity["video"] + 1e-6
        self._last_dispatch = {"velocity": "torch_cpu", "solver": "torch_cpu"}
        if self.fault == "hidden_fallback" and index == self.fault_step:
            self._last_dispatch = {"velocity": "reference_fallback", "solver": "torch_cpu"}
        latent, history, mean, std = {}, {}, {}, {}
        for s in self.streams:
            prev = solver_state[s + "_prev_velocity"].float()
            v = velocity[s].float()
            use_history = index > 0 and self.fault != "solver_history"
            v_used = 1.5 * v - 0.5 * prev if use_history else v
            dt = sigma_next[s] - sigma[s]
            x = state[s].float() + dt * v_used
            mean[s], std[s] = x, torch.tensor([0.05 * abs(dt) ** 0.5 if s in draws else 0.0])
            skip_noise = self.fault == "missing_draw" and index == self.fault_step
            if s in draws and not skip_noise:
                x = x + 0.05 * abs(dt) ** 0.5 * draws[s].float()
            latent[s] = x.to(self.dtype)
            history[s + "_prev_velocity"] = velocity[s]
        outputs = {"velocity": velocity, "latent": latent}
        if self.export_correction:
            outputs.update({tiers.PREV_SAMPLE_MEAN: mean, tiers.NOISE_STD_DEV: std})
        return outputs, history

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self._last_dispatch)


DECLARED_DISPATCH = {"solver": "torch_cpu", "velocity": "torch_cpu"}

__all__ = ["DECLARED_DISPATCH", "FAULTS", "SyntheticAVFlow"]
