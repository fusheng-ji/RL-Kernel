# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Live MiniMax-H3 adapter for the shared trajectory contract (RFC #420 stack).

Runs the full H3 transformer as a multi-step flow-matching Euler ODE sampler
(``x += (s - s') v``, FP32 latents, video + audio, per-modality timesteps
``t = 1 - sigma``), behind the
``DenoisingAdapter`` protocol so the shared capture / forced / free-running replay and
comparison apply. Sigma grids come from the H3 reference schedule
(``NativeH3SigmaScheduleOp``; video shift 12, audio shift 3 by default).

``layout`` places the request alone (``single``) or as row 1 of a batch of two beside an
unrelated request (``batched``). ``execution`` selects the provider's own kernels
(``provider``) or the RL-Kernel candidate ops (``candidate``), optionally with the strict
boundary rows (``strict_boundaries``; SM90-only today). Each step runs in its own
``full_model_execution`` context, and the dispatch witness is the candidate ops' actual
backends after the step.

The H3 velocity points to the data (``x0 = x + sigma v``), the opposite of the usual flow
convention, so a step towards smaller sigma *adds* ``(s - s') v``. The solver record names
the convention: artifacts recorded before this was corrected do not compare with new ones.

``sampler`` is the deterministic ``euler_ode`` above (``rng_kind == "none"``) or ``cps``, the
stochastic H3 transition of the verl-omni recipe (``minimax_h3.transition``). CPS draws one
sealed per-sample noise per step and exports the two fields a ``corrected`` consistency tier
needs, ``rollout_prev_sample_mean`` and ``rollout_noise_std_dev``, as boundaries.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import torch

from rl_engine.contracts.trajectory import tiers

LAYOUTS = ("single", "batched")
BATCH = {"single": "single", "batched": "row1_of_2"}  # batch composition each layout runs
EXECUTIONS = ("provider", "candidate")
SAMPLERS = ("euler_ode", "cps")


def h3_sigma_grids(num_steps: int, shifts: Mapping[str, float]) -> dict[str, list[float]]:
    """Per-modality H3 reference grids with ``num_steps + 1`` entries each."""

    from rl_engine.reference.minimax_h3.sigma_schedule import NativeH3SigmaScheduleOp

    op = NativeH3SigmaScheduleOp()
    grids = {}
    for stream, shift in shifts.items():
        sigmas = op(num_steps + 1, shift=shift).sigmas
        if sigmas.numel() != num_steps + 1:
            raise ValueError(f"{stream}: shift {shift} collapses the {num_steps}-step grid")
        grids[stream] = [float(s) for s in sigmas]
    return grids


def checkpoint_identity(checkpoint_dir: Any) -> dict[str, Any]:
    """Identity of the transformer weights without reading them: index + config digests."""

    from pathlib import Path

    root = Path(checkpoint_dir) / "transformer"
    out: dict[str, Any] = {"name": "minimax_h3", "component": "transformer"}
    for name in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
        path = root / name
        if path.exists():
            out[name + ".sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


class H3LiveAdapter:
    """``DenoisingAdapter`` over the full H3 transformer (see module docstring)."""

    streams = ("video", "audio")
    state_boundary = "latent"

    def __init__(
        self,
        model: Any,
        base: Mapping[str, Any],
        noise: Mapping[str, Any],
        *,
        model_identity: Mapping[str, Any],
        sigma_grids: Mapping[str, list[float]],
        layout: str = "single",
        execution: str = "provider",
        strict_boundaries: bool = False,
        perturb_step: int | None = None,
        input_dtype: torch.dtype = torch.bfloat16,
        sampler: str = "euler_ode",
        noise_seed: int = 0,
    ) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        if execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {EXECUTIONS}")
        if sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of {SAMPLERS}")
        if strict_boundaries and execution != "candidate":
            raise ValueError("strict_boundaries applies to candidate execution only")
        self.model, self.base, self.noise = model, base, noise
        self.layout, self.execution = layout, execution
        self.strict_boundaries = strict_boundaries
        self.perturb_step = perturb_step
        self.input_dtype = input_dtype  # float32 for the FP32 reference model
        self._identity = dict(model_identity)
        self._grids = {s: list(sigma_grids[s]) for s in self.streams}
        self.num_steps = len(self._grids["video"]) - 1
        self.sampler, self.noise_seed = sampler, noise_seed
        cps = sampler == "cps"
        self.rng_kind = "materialized" if cps else "none"
        exported = (tiers.PREV_SAMPLE_MEAN, tiers.NOISE_STD_DEV) if cps else ()
        self.boundaries: tuple[str, ...] = ("velocity", *exported, "latent")
        self.other = {
            k: torch.randn(v.shape, generator=torch.Generator().manual_seed(77 + i)).to(v.device)
            for i, (k, v) in enumerate(noise.items())
        }
        self._witness: dict[str, str] = {}
        self._ops = None
        if execution == "candidate":
            from rl_engine.validation.models import h3_full_model as fm

            self._ops = fm.h3_block.CandidateOps(device=next(model.parameters()).device)
            self.declared_dispatch = self._dispatch_of(fm.require_candidate_cuda(self._ops))
        else:
            self.declared_dispatch = {"execution": "provider"}

    def _dispatch_of(self, backends: Mapping[str, Any]) -> dict[str, str]:
        out = {"execution": self.execution, "strict_boundaries": str(self.strict_boundaries)}
        out.update({f"backend.{k}": str(v) for k, v in sorted(backends.items())})
        return out

    # --- identity / inputs ------------------------------------------------------------

    def run_conditions(self) -> dict[str, str]:
        """What this run executes under, for ``profile["run_conditions"]``."""

        arch = "cpu"
        if self.noise["video"].is_cuda:
            major, minor = torch.cuda.get_device_capability(self.noise["video"].device)
            arch = f"sm{major}{minor}"
        return {
            "arch": arch,
            "precision": str(self.input_dtype).split(".")[-1],
            "batch": BATCH[self.layout],
            "parallel": "none",
        }

    def describe_model(self) -> Mapping[str, Any]:
        return dict(self._identity)

    def describe_solver(self) -> Mapping[str, Any]:
        if self.sampler == "cps":
            from rl_engine.models.minimax_h3 import transition

            return {
                "family": "flow_cps",
                "contract": transition.CONTRACT,
                "noise_level": transition.NOISE_LEVEL,
                "num_steps": self.num_steps,
                "fp32_latents": True,
            }
        return {
            "family": "flow_euler_ode",
            "velocity": "data_ward",
            "num_steps": self.num_steps,
            "fp32_latents": True,
        }

    def sigma_grids(self) -> Mapping[str, list[float]]:
        return {s: list(g) for s, g in self._grids.items()}

    def initial_state(self) -> Mapping[str, Any]:
        return {s: self.noise[s].clone() for s in self.streams}

    def initial_solver_state(self) -> Mapping[str, Any]:
        return {}

    def draw(self, index: int) -> Mapping[str, Any]:
        if self.sampler != "cps":
            return {}
        from rl_engine.models.minimax_h3.transition import step_noise

        return {
            s: step_noise(self.noise_seed, index, 0, s, tuple(self.noise[s].shape[1:]))[None]
            for s in self.streams
        }

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self._witness)

    # --- step -------------------------------------------------------------------------

    def _cps_outputs(
        self,
        index: int,
        state: Mapping[str, Any],
        velocity: Mapping[str, Any],
        draws: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        from rl_engine.models.minimax_h3.transition import h3_sample_previous_step

        outputs: dict[str, dict[str, Any]] = {b: {} for b in self.boundaries}
        for s in self.streams:
            x_prev, _, mean, std, _ = h3_sample_previous_step(
                state[s],
                velocity[s],
                torch.tensor(self._grids[s], dtype=torch.float32),
                index,
                noise=draws[s],
                return_log_prob=False,
            )
            outputs["velocity"][s] = velocity[s]
            outputs[tiers.PREV_SAMPLE_MEAN][s] = mean
            outputs[tiers.NOISE_STD_DEV][s] = std  # CPS: the effective std, no sqrt(dt)
            outputs["latent"][s] = x_prev
        return outputs

    def step(
        self,
        index: int,
        state: Mapping[str, Any],
        draws: Mapping[str, Any],
        solver_state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Any]]:
        from rl_engine.validation.models.h3_full_model import FullModelTrace, full_model_execution

        device = self.noise["video"].device  # replayed states arrive as CPU copies
        video, audio = state["video"].to(device), state["audio"].to(device)
        sig_v, sig_v_next = self._grids["video"][index], self._grids["video"][index + 1]
        sig_a, sig_a_next = self._grids["audio"][index], self._grids["audio"][index + 1]
        enc = self.base["encoder_hidden_states"].detach()
        if self.layout == "single":
            dt = self.input_dtype
            hs, ahs, es = video.to(dt), audio.to(dt), enc  # enc as before (FP32)
        else:  # the request is row 1, an unrelated one is row 0
            dt = self.input_dtype
            hs = torch.cat([self.other["video"].to(dt), video.to(dt)])
            ahs = torch.cat([self.other["audio"].to(dt), audio.to(dt)])
            es = torch.cat([enc * 0.5, enc])
        # Per-modality noise levels as the provider pipeline's row timestep plan does
        # (t = 1 - sigma, unscaled): table row 0 = text (the harness's stand-in 0.0),
        # row 1 = video rows, row 2 = audio rows.
        tags = self.base["token_tags"]
        indices = self.base["timestep_indices"].clone()
        indices[tags == 2] = 2
        inputs = {
            **self.base,
            "hidden_states": hs,
            "audio_hidden_states": ahs,
            "encoder_hidden_states": es,
            "timestep": torch.tensor([0.0, 1.0 - sig_v, 1.0 - sig_a], device=hs.device),
            "timestep_indices": indices,
        }
        trace = FullModelTrace()
        execution = full_model_execution(
            self.model,
            candidate=self.execution == "candidate",
            trace=trace,
            ops=self._ops,
            strict_boundaries=self.strict_boundaries,
        )
        with torch.no_grad(), execution:
            v_video, v_audio = self.model(**inputs)
        row = 0 if self.layout == "single" else 1
        v_video, v_audio = v_video[row : row + 1].float(), v_audio[row : row + 1].float()
        if self.perturb_step == index:
            v_video = v_video.clone()
            v_video.view(-1)[0] = torch.nextafter(v_video.view(-1)[0], v_video.new_tensor(1e9))
        self._witness = (
            self._dispatch_of(trace.actual_backends)
            if self.execution == "candidate"
            else {"execution": "provider"}
        )
        if self.sampler == "cps":
            state = {"video": video, "audio": audio}
            velocity = {"video": v_video, "audio": v_audio}
            return self._cps_outputs(index, state, velocity, draws), {}
        next_video = video + (sig_v - sig_v_next) * v_video
        next_audio = audio + (sig_a - sig_a_next) * v_audio
        return (
            {
                "velocity": {"video": v_video, "audio": v_audio},
                "latent": {"video": next_video, "audio": next_audio},
            },
            {},
        )


__all__ = [
    "BATCH",
    "EXECUTIONS",
    "LAYOUTS",
    "SAMPLERS",
    "H3LiveAdapter",
    "checkpoint_identity",
    "h3_sigma_grids",
]
