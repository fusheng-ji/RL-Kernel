# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Stochastic diffusion-policy trajectories: batched rollout and forced re-scoring.

A diffusion policy samples ``x_(k+1) ~ N(mean(x_k), std_k)``. Training scores the *stored*
``x_(k+1)`` again and divides the two probabilities. This module records the rollout side and
recomputes the training side on top of the shared trajectory contract (F1):

* :func:`rollout` runs any number of samples in one batch and seals **one artifact per
  sample**, with boundaries ``velocity -> mean -> log_prob -> latent``;
* :func:`score` recomputes recorded samples in any other batch composition through F1's
  forced :func:`~rl_engine.validation.trajectory.replay.replay`. ``log_prob`` is the
  probability of the recorded next latent, as a trainer computes it. Scoring a freshly drawn
  ``mean + std * eps`` instead would cancel any error of ``mean``, so it is never done;
  ``latent`` is that fresh draw and checks the noise separately.

The transition is :func:`rl_engine.models.minimax_h3.transition.h3_sample_previous_step` (CPS,
``h3-row-mean-v1`` log-prob mean, velocity pointing to the data). It needs CUDA for the
log-prob mean only; on CPU :func:`reference_row_sums`, the same additions in the same order, is
used so the contract can be tested without a GPU.

The policy part of a record lives in ``artifact["metadata"]["policy"]`` (``POLICY_SCHEMA``):
version, version lag, weight hashes, seed, SDE window, batch composition and, per step, the
version that was *measured*, the mean and log-prob digests and the exact log-prob. Tensors stay
outside the artifact and are referenced by hash.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.models.minimax_h3 import transition as tr
from rl_engine.validation.trajectory import replay as rp

POLICY_SCHEMA = "rlkernel.trajectory_policy.v1"
BOUNDARIES: tuple[str, ...] = ("velocity", "mean", "log_prob", "latent")
STATE_BOUNDARY = "latent"
# Dispatch keys with this prefix state a dtype; a difference there is a precision violation.
PRECISION_PREFIX = "precision."
INITIAL_NOISE_STEP = -1


class FlowPolicy(Protocol):
    """A velocity model whose weights are a versioned policy."""

    streams: tuple[str, ...]

    def describe_model(self) -> Mapping[str, Any]:
        """Identity of the base model *and* of the policy weights installed now."""

    def sigma_grids(self) -> Mapping[str, list[float]]:
        """Per-stream sigma grid, ``num_steps + 1`` entries, ending at zero."""

    def latent_shape(self, stream: str) -> tuple[int, ...]:
        """Shape of one sample's latent, without the batch dimension."""

    def velocity(
        self, index: int, states: Mapping[str, Any], sample_ids: Sequence[int]
    ) -> Mapping[str, Any]:
        """Data-ward velocity of a ``(B, ...)`` batch at step ``index``."""

    def declared_dispatch(self) -> Mapping[str, str]:
        """Kernels and dtypes this configuration is meant to run."""

    def dispatch_witness(self) -> Mapping[str, str]:
        """Kernels and dtypes the last :meth:`velocity` call actually ran."""

    def policy_witness(self) -> tuple[int, str]:
        """``(version, sha256)`` of the weights installed now, hashed from the live tensors."""


@dataclass(frozen=True)
class SDEWindow:
    """The steps that add noise. Other steps are deterministic and have no probability."""

    steps: tuple[int, ...]
    noise_level: float = tr.NOISE_LEVEL

    def level(self, index: int) -> float:
        return self.noise_level if index in self.steps else 0.0

    def describe(self) -> dict[str, Any]:
        return {
            "steps": list(self.steps),
            "noise_level": self.noise_level,
            "sde_type": tr.SDE_TYPE,
            "contract": tr.CONTRACT,
        }


@dataclass(frozen=True)
class Request:
    sample_id: int
    seed: int


@dataclass
class Record:
    """One sample's sealed artifact and the tensors its digests refer to."""

    artifact: dict[str, Any]
    tensors: dict[str, Any] = field(repr=False)

    @property
    def policy(self) -> dict[str, Any]:
        return self.artifact["metadata"]["policy"]

    @property
    def sample_id(self) -> int:
        return int(self.policy["sample_id"])


# --- the transition -------------------------------------------------------------------------


def reference_row_sums(x: torch.Tensor) -> torch.Tensor:
    """CPU reference of ``h3-row-mean-v1`` (``row_mean.row_sums``): the same FP32 additions in
    the same order. It is a test oracle and the CPU path, not a second kernel."""

    from rl_engine.backends.shared.triton.reduction.row_mean import BLOCK, CHUNK

    if x.dim() != 2 or x.dtype != torch.float32 or x.shape[1] == 0:
        raise TypeError("reference_row_sums takes a non-empty (B, K) FP32 tensor")

    def lanes(values: torch.Tensor) -> torch.Tensor:  # (B, n * BLOCK) -> (B,)
        acc = torch.zeros(values.shape[0], BLOCK)
        for part in values.split(BLOCK, dim=1):
            acc = acc + part
        while acc.shape[1] > 1:
            acc = acc[:, 0::2] + acc[:, 1::2]
        return acc[:, 0]

    def pad(values: torch.Tensor, multiple: int) -> torch.Tensor:
        return torch.nn.functional.pad(values, (0, -values.shape[1] % multiple))

    chunks = pad(x.detach().cpu(), CHUNK).split(CHUNK, dim=1)
    partial = torch.stack([lanes(c) for c in chunks], dim=1)
    return lanes(pad(partial, BLOCK))


def log_prob_of(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigmas: Sequence[float],
    index: int,
    noise_level: float,
    next_sample: torch.Tensor,
) -> torch.Tensor:
    """``(B,)`` FP32 log-prob of the stored ``next_sample``."""

    grid = torch.tensor(list(sigmas), dtype=torch.float32)
    on_gpu = sample.is_cuda
    _, log_prob, mean, _, _ = tr.h3_sample_previous_step(
        sample,
        velocity,
        grid,
        index,
        noise_level=noise_level,
        prev_sample=next_sample,
        return_log_prob=on_gpu,
    )
    if on_gpu:
        assert log_prob is not None
        return log_prob
    flat = (-((next_sample.detach() - mean) ** 2)).reshape(sample.shape[0], -1)
    return reference_row_sums(flat) / flat.shape[1]


def sample_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigmas: Sequence[float],
    index: int,
    noise_level: float,
    noise: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(next_sample, mean)`` of one CPS step; ``noise=None`` on a deterministic step."""

    grid = torch.tensor(list(sigmas), dtype=torch.float32)
    drawn = torch.zeros_like(sample) if noise is None else noise
    prev, _, mean, _, _ = tr.h3_sample_previous_step(
        sample, velocity, grid, index, noise_level=noise_level, noise=drawn, return_log_prob=False
    )
    return prev, mean


def step_std(sigmas: Sequence[float], index: int, noise_level: float) -> float:
    """The transition's standard deviation at step ``index``, as the transition computes it."""

    one = torch.zeros(1, 1)
    grid = torch.tensor(list(sigmas), dtype=torch.float32)
    out = tr.h3_sample_previous_step(
        one, one, grid, index, noise_level=noise_level, noise=one, return_log_prob=False
    )
    return float(out[3])


def _rows(x: torch.Tensor, row: int) -> torch.Tensor:
    return x[row : row + 1]


def is_stochastic(window: SDEWindow, grids: Mapping[str, Sequence[float]], index: int) -> bool:
    """Whether the step has a real probability: inside the window, and not the step to zero."""

    return window.level(index) > 0.0 and all(g[index + 1] > 0.0 for g in grids.values())


# --- rollout --------------------------------------------------------------------------------


def solver_description(window: SDEWindow, num_steps: int) -> dict[str, Any]:
    return {"family": "flow_cps_sde", "num_steps": num_steps, "sde_window": window.describe()}


def rollout(
    policy: FlowPolicy,
    requests: Sequence[Request],
    window: SDEWindow,
    *,
    profile_id: str,
    before_step: Callable[[int], None] | None = None,
    latest_version: Callable[[], int] | None = None,
    label: str = "rollout",
) -> list[Record]:
    """Sample every request in one batch and seal one artifact per request.

    Noise comes from ``step_noise(seed, step, sample_id, stream)``, so a sample's draws do not
    depend on its batch. ``before_step(k)`` runs before step ``k``'s forward (the place where an
    asynchronous weight sync can land); the weights are hashed again after it at every step.

    ``latest_version()`` is read when the last step ends: ``version_lag`` is how far the sample
    is behind the newest published version at that moment. It is ``None`` without a source.
    """

    if not requests or len({r.sample_id for r in requests}) != len(requests):
        raise ValueError("requests must be non-empty with distinct sample ids")
    grids = {s: list(g) for s, g in policy.sigma_grids().items()}
    num_steps = len(grids[policy.streams[0]]) - 1
    if any(not 0 <= k < num_steps for k in window.steps):
        raise ValueError(f"the SDE window {window.steps} leaves the {num_steps}-step grid")
    ids = [r.sample_id for r in requests]
    state = {
        s: torch.cat(
            [
                tr.step_noise(
                    r.seed, INITIAL_NOISE_STEP, r.sample_id, s, (1, *policy.latent_shape(s))
                )
                for r in requests
            ]
        )
        for s in policy.streams
    }
    version, weights_sha = policy.policy_witness()
    recorders, metas = [], []
    for row, request in enumerate(requests):
        meta: dict[str, Any] = {
            "schema": POLICY_SCHEMA,
            "version": version,
            "version_lag": None,
            "weights_sha256": weights_sha,
            "base_sha256": dg.json_sha256(base_identity(policy.describe_model())),
            "sample_id": request.sample_id,
            "seed": request.seed,
            "sde_window": window.describe(),
            "batch": {"size": len(requests), "row": row, "sample_ids": ids},
            "steps": [],
        }
        metas.append(meta)
        recorders.append(
            schema.TrajectoryRecorder(
                streams=policy.streams,
                boundaries=BOUNDARIES,
                state_boundary=STATE_BOUNDARY,
                initial_state={s: _rows(state[s], row) for s in policy.streams},
                sigma_grids=grids,
                num_steps=num_steps,
                model=policy.describe_model(),
                solver=solver_description(window, num_steps),
                profile=rp.build_profile(profile_id, dispatch=policy.declared_dispatch()),
                rng_kind="materialized",
                label=f"{label}-{request.sample_id}",
                metadata={"mode": "rollout", "policy": meta},
                keep_tensors=True,
            )
        )
    for index in range(num_steps):
        if before_step is not None:
            before_step(index)
        step_version, step_sha = policy.policy_witness()
        velocity = {s: v.detach() for s, v in policy.velocity(index, state, ids).items()}
        stochastic = is_stochastic(window, grids, index)
        outputs: dict[str, dict[str, Any]] = {b: {} for b in BOUNDARIES}
        draws: dict[str, Any] = {}
        for s in policy.streams:
            v = velocity[s]
            x = state[s].to(v.device)
            if window.level(index) > 0.0:
                shape = (1, *policy.latent_shape(s))
                noise = [tr.step_noise(r.seed, index, r.sample_id, s, shape) for r in requests]
                draws[s] = torch.cat(noise).to(v.device)
            nxt, mean = sample_step(x, v, grids[s], index, window.level(index), draws.get(s))
            logp = log_prob_of(x, v, grids[s], index, window.level(index), nxt)
            outputs["velocity"][s], outputs["mean"][s] = v, mean
            outputs["log_prob"][s], outputs["latent"][s] = logp, nxt
        witness = policy.dispatch_witness()
        for row, rec in enumerate(recorders):
            body = rec.record_step(
                index,
                outputs={
                    b: {s: _rows(t, row) for s, t in by_stream.items()}
                    for b, by_stream in outputs.items()
                },
                draws={s: _rows(t, row) for s, t in draws.items()},
                dispatch=witness,
            )
            metas[row]["steps"].append(
                {
                    "version": step_version,
                    "weights_sha256": step_sha,
                    "stochastic": stochastic,
                    "mean_sha256": dict(body["digests"]["mean"]),
                    "log_prob_sha256": dict(body["digests"]["log_prob"]),
                    "log_prob": {
                        s: float(outputs["log_prob"][s][row]).hex() for s in policy.streams
                    },
                }
            )
        state = outputs["latent"]
    if latest_version is not None:
        lag = latest_version() - version
        for meta in metas:
            meta["version_lag"] = lag
    return [Record(rec.seal(), rec.tensors) for rec in recorders]


def base_identity(model: Mapping[str, Any]) -> dict[str, Any]:
    """The model identity without the policy weights (what a LoRA snapshot applies to)."""

    return {k: v for k, v in model.items() if k != "policy"}


# --- forced re-scoring ----------------------------------------------------------------------


class ForcedBatch:
    """One training micro-batch: recorded rows whose recorded states are recomputed together.

    Each step's forward runs once for the whole batch and is shared by the rows' replays."""

    def __init__(self, policy: FlowPolicy, records: Sequence[Record], *, grad: bool = False):
        if not records:
            raise ValueError("a micro-batch needs at least one record")
        self.policy, self.records, self.grad = policy, list(records), grad
        self.ids = [r.sample_id for r in self.records]
        self._outputs: dict[int, dict[str, dict[str, Any]]] = {}
        self.witness: dict[int, dict[str, str]] = {}
        solvers = [r.artifact["solver"] for r in self.records]
        if any(s != solvers[0] for s in solvers):
            raise ValueError("a micro-batch mixes SDE windows or step counts")
        win = solvers[0]["sde_window"]
        self.window = SDEWindow(tuple(win["steps"]), float(win["noise_level"]))

    def _stack(self, key: Callable[[str], str], stream: str) -> torch.Tensor:
        return torch.cat([r.tensors[key(stream)] for r in self.records])

    def outputs(self, index: int) -> dict[str, dict[str, Any]]:
        if index in self._outputs:
            return self._outputs[index]
        streams, level = self.policy.streams, self.window.level(index)
        state = {
            s: self._stack(lambda t: schema.tensor_key(index - 1, STATE_BOUNDARY, t), s)
            for s in streams
        }
        grids = self.policy.sigma_grids()
        with torch.set_grad_enabled(self.grad):
            velocity = self.policy.velocity(index, state, self.ids)
        self.witness[index] = dict(self.policy.dispatch_witness())
        out: dict[str, dict[str, Any]] = {b: {} for b in BOUNDARIES}
        with torch.no_grad():
            for s in streams:
                v = velocity[s].detach()
                x = state[s].to(v.device)
                stored = self._stack(lambda t: schema.tensor_key(index, STATE_BOUNDARY, t), s)
                noise = None
                if level > 0.0:
                    noise = self._stack(lambda t: schema.draw_key(index, t), s).to(v.device)
                nxt, mean = sample_step(x, v, grids[s], index, level, noise)
                logp = log_prob_of(x, v, grids[s], index, level, stored.to(v.device))
                for b, t in zip(BOUNDARIES, (v, mean, logp, nxt)):
                    out[b][s] = t.cpu()
        self._outputs[index] = out
        return out


class RowScorer:
    """Row ``row`` of a :class:`ForcedBatch` as an F1 ``DenoisingAdapter``."""

    boundaries = BOUNDARIES
    state_boundary = STATE_BOUNDARY
    rng_kind = "materialized"

    def __init__(self, batch: ForcedBatch, row: int):
        self.batch, self.row = batch, row
        self.streams = batch.policy.streams
        self.record = batch.records[row]
        self._last = 0

    def describe_model(self) -> Mapping[str, Any]:
        return self.batch.policy.describe_model()

    def describe_solver(self) -> Mapping[str, Any]:
        steps = len(self.batch.policy.sigma_grids()[self.streams[0]]) - 1
        return solver_description(self.batch.window, steps)

    def sigma_grids(self) -> Mapping[str, list[float]]:
        return self.batch.policy.sigma_grids()

    def initial_state(self) -> Mapping[str, Any]:
        raise RuntimeError("a RowScorer only replays a recorded trajectory")

    def initial_solver_state(self) -> Mapping[str, Any]:
        return {}

    def draw(self, index: int) -> Mapping[str, Any]:
        raise RuntimeError("a RowScorer only replays a recorded trajectory")

    def step(
        self,
        index: int,
        state: Mapping[str, Any],
        draws: Mapping[str, Any],
        solver_state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Any]]:
        for s in self.streams:  # the shared forward ran on the record: only forced mode is valid
            held = self.record.tensors[schema.tensor_key(index - 1, STATE_BOUNDARY, s)]
            if not torch.equal(state[s], held):
                raise ValueError("a RowScorer runs under forced replay only")
        self._last = index
        out = self.batch.outputs(index)
        return {b: {s: _rows(t, self.row) for s, t in out[b].items()} for b in out}, {}

    def dispatch_witness(self) -> Mapping[str, str]:
        return self.batch.witness[self._last]


@dataclass
class Score:
    """One recorded sample and its training-side recomputation."""

    record: Record
    candidate: dict[str, Any]
    tensors: dict[str, Any] = field(repr=False)
    report: dict[str, Any] = field(repr=False)
    batch: list[int]


def score(
    policy: FlowPolicy,
    records: Sequence[Record],
    micro_batches: Sequence[Sequence[int]],
    *,
    profile_id: str,
    grad: bool = False,
) -> list[Score]:
    """Recompute ``records`` under F1 forced replay in the given micro-batches.

    ``micro_batches`` lists sample ids, in row order; every record must appear exactly once.
    ``grad`` runs the forwards with autograd on, as a training pass does.
    """

    by_id = {r.sample_id: r for r in records}
    flat = [i for batch in micro_batches for i in batch]
    if sorted(flat) != sorted(by_id) or len(by_id) != len(records):
        raise ValueError("micro_batches must hold every recorded sample exactly once")
    out = []
    for ids in micro_batches:
        batch = ForcedBatch(policy, [by_id[i] for i in ids], grad=grad)
        for row, record in enumerate(batch.records):
            report, candidate, tensors = rp.replay(
                RowScorer(batch, row),
                record.artifact,
                record.tensors,
                mode="forced",
                profile=rp.build_profile(profile_id, dispatch=policy.declared_dispatch()),
                label=f"train-{record.sample_id}",
            )
            out.append(Score(record, candidate, tensors, report, list(ids)))
    return out


__all__ = [
    "BOUNDARIES",
    "POLICY_SCHEMA",
    "PRECISION_PREFIX",
    "FlowPolicy",
    "ForcedBatch",
    "Record",
    "Request",
    "RowScorer",
    "SDEWindow",
    "Score",
    "base_identity",
    "log_prob_of",
    "reference_row_sums",
    "rollout",
    "sample_step",
    "score",
    "step_std",
]
