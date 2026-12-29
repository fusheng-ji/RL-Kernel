# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Stochastic diffusion-policy trajectories: batched rollout and forced re-scoring.

A diffusion policy samples ``x_(k+1) ~ N(mean(x_k), std_k)``. Training scores the *stored*
``x_(k+1)`` again and divides the two probabilities. This module records the rollout side and
recomputes the training side on top of the shared trajectory contract:

* :func:`rollout` runs any number of samples in one batch and seals **one artifact per
  sample**, with boundaries ``velocity -> mean -> log_prob -> latent``;
* :func:`score` recomputes recorded samples in any other batch composition, every step from the
  recorded state. ``log_prob`` is the probability of the recorded next latent, as a trainer
  computes it. Scoring a freshly drawn ``mean + std * eps`` instead would cancel any error of
  ``mean``, so it is never done; ``latent`` is that fresh draw and checks the noise separately.

The model and its sampler come from the caller (:class:`FlowPolicy`, :class:`Transition`).

The policy part of a record lives in ``artifact["metadata"]["policy"]``
(:mod:`rl_engine.contracts.trajectory.policy_record`): version, version lag, weight hashes, seed,
SDE window, batch composition and, per step, the version that was *measured*, the mean and
log-prob digests and the exact log-prob. Tensors stay outside the artifact and are referenced by
hash.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.contracts.trajectory.policy_record import POLICY_SCHEMA, policy_of
from rl_engine.validation.trajectory import replay as rp

BOUNDARIES: tuple[str, ...] = ("velocity", "mean", "log_prob", "latent")
STATE_BOUNDARY = "latent"
# Dispatch keys with this prefix state a dtype; a difference there is a precision violation.
PRECISION_PREFIX = "precision."
INITIAL_NOISE_STEP = -1


class Transition(Protocol):
    """How a sampler turns a velocity into the next latent and its probability."""

    family: str  # name of the solver in the artifact

    def describe(self) -> Mapping[str, Any]:
        """Sampler type and contract; sealed with the SDE window."""

    def noise(
        self, seed: int, step: int, sample_id: int, stream: str, shape: tuple[int, ...]
    ) -> torch.Tensor:
        """One sample's FP32 draw (step -1: the initial latent), independent of its batch."""

    def step(
        self,
        sample: torch.Tensor,
        velocity: torch.Tensor,
        sigmas: Sequence[float],
        index: int,
        noise_level: float,
        noise: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(next latent, mean)``; ``noise`` is ``None`` on a deterministic step."""

    def log_prob(
        self,
        sample: torch.Tensor,
        velocity: torch.Tensor,
        sigmas: Sequence[float],
        index: int,
        noise_level: float,
        next_sample: torch.Tensor,
    ) -> torch.Tensor:
        """``(B,)`` FP32 log-prob of a stored ``next_sample``, as the trainer computes it."""

    def std(self, sigmas: Sequence[float], index: int, noise_level: float) -> float:
        """Standard deviation of the step's noise."""


class FlowPolicy(Protocol):
    """A velocity model whose weights are a versioned policy."""

    streams: tuple[str, ...]
    transition: Transition

    def base_model(self) -> Mapping[str, Any]:
        """Identity of the model without the policy weights: what a LoRA snapshot applies to."""

    def sigma_grids(self) -> Mapping[str, list[float]]:
        """Per-stream sigma grid, ``num_steps + 1`` entries, ending at zero."""

    def latent_shape(self, stream: str) -> tuple[int, ...]:
        """Shape of one sample's latent, without the batch dimension."""

    def velocity(
        self, index: int, states: Mapping[str, Any], sample_ids: Sequence[int]
    ) -> Mapping[str, Any]:
        """Velocity of a ``(B, ...)`` batch at step ``index``, in the transition's convention."""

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
    noise_level: float

    def level(self, index: int) -> float:
        return self.noise_level if index in self.steps else 0.0

    def describe(self, transition: Transition) -> dict[str, Any]:
        return {
            "steps": list(self.steps),
            "noise_level": self.noise_level,
            **transition.describe(),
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
        return policy_of(self.artifact)

    @property
    def sample_id(self) -> int:
        return int(self.policy["sample_id"])


@dataclass
class Score:
    """One recorded sample and its training-side recomputation."""

    record: Record
    candidate: dict[str, Any]
    tensors: dict[str, Any] = field(repr=False)
    report: dict[str, Any] = field(repr=False)


def _row(outputs: Mapping[str, Mapping[str, Any]], row: int) -> dict[str, dict[str, Any]]:
    return {b: {s: t[row : row + 1] for s, t in named.items()} for b, named in outputs.items()}


def _recorder(
    policy: FlowPolicy,
    window: SDEWindow,
    grids: Mapping[str, list[float]],
    initial: Mapping[str, torch.Tensor],
    **identity: Any,
) -> schema.TrajectoryRecorder:
    num_steps = len(grids[policy.streams[0]]) - 1
    return schema.TrajectoryRecorder(
        streams=policy.streams,
        boundaries=BOUNDARIES,
        state_boundary=STATE_BOUNDARY,
        initial_state=initial,
        sigma_grids=grids,
        num_steps=num_steps,
        solver={
            "family": policy.transition.family,
            "num_steps": num_steps,
            "sde_window": window.describe(policy.transition),
        },
        rng_kind="materialized",
        keep_tensors=True,
        **identity,
    )


def _model(policy: FlowPolicy, weights_sha256: str) -> dict[str, Any]:
    return {**policy.base_model(), "policy": {"weights_sha256": weights_sha256}}


def _step(
    policy: FlowPolicy,
    window: SDEWindow,
    grids: Mapping[str, list[float]],
    index: int,
    state: Mapping[str, torch.Tensor],
    noise: Mapping[str, torch.Tensor],
    ids: Sequence[int],
    *,
    stored: Mapping[str, torch.Tensor] | None = None,
    grad: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    """One forward and one transition of a batch: ``outputs[boundary][stream]``.

    The log-prob is that of ``stored``, or of the latent drawn here when there is none.
    """

    with torch.set_grad_enabled(grad):
        velocity = policy.velocity(index, state, ids)
    level = window.level(index)
    outputs: dict[str, dict[str, torch.Tensor]] = {b: {} for b in BOUNDARIES}
    with torch.no_grad():
        for s in policy.streams:
            v = velocity[s].detach()
            x, eps = state[s].to(v.device), noise[s].to(v.device) if s in noise else None
            latent, mean = policy.transition.step(x, v, grids[s], index, level, eps)
            scored = latent if stored is None else stored[s].to(v.device)
            log_prob = policy.transition.log_prob(x, v, grids[s], index, level, scored)
            for boundary, tensor in zip(BOUNDARIES, (v, mean, log_prob, latent)):
                outputs[boundary][s] = tensor
    return outputs


def rollout(
    policy: FlowPolicy,
    requests: Sequence[Request],
    window: SDEWindow,
    *,
    profile_id: str,
    before_step: Callable[[int], None] | None = None,
    latest_version: Callable[[], int] | None = None,
) -> list[Record]:
    """Sample every request in one batch and seal one artifact per request.

    Noise comes from ``transition.noise(seed, step, sample_id, stream)``, so a sample's draws do
    not depend on its batch. ``before_step(k)`` runs before step ``k``'s forward (the place where
    an asynchronous weight sync can land); the weights are hashed again after it at every step.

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

    def draw(index: int) -> dict[str, torch.Tensor]:
        return {
            s: torch.cat(
                [
                    policy.transition.noise(
                        r.seed, index, r.sample_id, s, (1, *policy.latent_shape(s))
                    )
                    for r in requests
                ]
            )
            for s in policy.streams
        }

    state = draw(INITIAL_NOISE_STEP)
    version, weights_sha = policy.policy_witness()
    base_sha = dg.json_sha256(dict(policy.base_model()))
    profile = rp.build_profile(profile_id, dispatch=policy.declared_dispatch())
    recorders, metas = [], []
    for row, request in enumerate(requests):
        meta: dict[str, Any] = {
            "schema": POLICY_SCHEMA,
            "version": version,
            "version_lag": None,
            "weights_sha256": weights_sha,
            "base_sha256": base_sha,
            "sample_id": request.sample_id,
            "seed": request.seed,
            "sde_window": window.describe(policy.transition),
            "batch": {"size": len(requests), "row": row, "sample_ids": ids},
            "steps": [],
        }
        metas.append(meta)
        recorders.append(
            _recorder(
                policy,
                window,
                grids,
                {s: t[row : row + 1] for s, t in state.items()},
                model=_model(policy, weights_sha),
                profile=profile,
                label=f"rollout-{request.sample_id}",
                metadata={"mode": "rollout", "policy": meta},
            )
        )
    for index in range(num_steps):
        if before_step is not None:
            before_step(index)
        step_version, step_sha = policy.policy_witness()
        noisy = window.level(index) > 0.0
        noise = draw(index) if noisy else {}
        outputs = _step(policy, window, grids, index, state, noise, ids)
        witness = policy.dispatch_witness()
        for row, rec in enumerate(recorders):
            one = _row(outputs, row)
            body = rec.record_step(
                index,
                outputs=one,
                draws={s: t[row : row + 1] for s, t in noise.items()},
                dispatch=witness,
            )
            metas[row]["steps"].append(
                {
                    "version": step_version,
                    "weights_sha256": step_sha,
                    # The step to sigma zero has no noise, so it has no probability either.
                    "stochastic": noisy and all(g[index + 1] > 0.0 for g in grids.values()),
                    "mean_sha256": dict(body["digests"]["mean"]),
                    "log_prob_sha256": dict(body["digests"]["log_prob"]),
                    "log_prob": {s: float(t).hex() for s, t in one["log_prob"].items()},
                }
            )
        state = outputs[STATE_BOUNDARY]
    if latest_version is not None:
        lag = latest_version() - version
        for meta in metas:
            meta["version_lag"] = lag
    return [Record(rec.seal(), rec.tensors) for rec in recorders]


def _score_batch(
    policy: FlowPolicy, records: Sequence[Record], profile: Mapping[str, Any], grad: bool
) -> list[Score]:
    solver = records[0].artifact["solver"]
    if any(r.artifact["solver"] != solver for r in records):
        raise ValueError("a micro-batch mixes SDE windows or step counts")
    window = SDEWindow(
        tuple(solver["sde_window"]["steps"]), float(solver["sde_window"]["noise_level"])
    )
    grids = {s: list(g) for s, g in policy.sigma_grids().items()}
    num_steps = len(grids[policy.streams[0]]) - 1
    if num_steps != records[0].artifact["num_steps"]:
        raise ValueError(f"the policy has {num_steps} steps, the records another number")

    def stacked(key: Callable[[str], str]) -> dict[str, torch.Tensor]:
        return {s: torch.cat([r.tensors[key(s)] for r in records]) for s in policy.streams}

    def latent(step: int) -> dict[str, torch.Tensor]:
        return stacked(lambda s: schema.tensor_key(step, STATE_BOUNDARY, s))

    initial = latent(schema.INITIAL_STEP)
    model = _model(policy, policy.policy_witness()[1])
    recorders = [
        _recorder(
            policy,
            window,
            grids,
            {s: t[row : row + 1] for s, t in initial.items()},
            model=model,
            profile=profile,
            label=f"train-{record.sample_id}",
            metadata={"mode": "forced"},
        )
        for row, record in enumerate(records)
    ]
    ids = [r.sample_id for r in records]
    for index in range(num_steps):
        noise = {}
        if window.level(index) > 0.0:
            noise = stacked(lambda s, k=index: schema.draw_key(k, s))  # type: ignore[misc]
        outputs = _step(
            policy,
            window,
            grids,
            index,
            latent(index - 1),
            noise,
            ids,
            stored=latent(index),
            grad=grad,
        )
        for row, rec in enumerate(recorders):
            rec.record_step(
                index,
                outputs=_row(outputs, row),
                draws={s: t[row : row + 1] for s, t in noise.items()},
                dispatch=policy.dispatch_witness(),
            )
    out = []
    for record, rec in zip(records, recorders):
        candidate = rec.seal()
        report = cmp.compare(
            record.artifact,
            candidate,
            reference_tensors=record.tensors,
            candidate_tensors=rec.tensors,
            mode="forced",
        )
        out.append(Score(record, candidate, rec.tensors, report))
    return out


def score(
    policy: FlowPolicy,
    records: Sequence[Record],
    micro_batches: Sequence[Sequence[int]],
    *,
    profile_id: str,
    grad: bool = False,
) -> list[Score]:
    """Recompute ``records`` from their own recorded states in the given micro-batches.

    ``micro_batches`` lists sample ids, in row order; every record must appear exactly once.
    ``grad`` runs the forwards with autograd on, as a training pass does.
    """

    by_id = {r.sample_id: r for r in records}
    flat = [i for batch in micro_batches for i in batch]
    if not all(micro_batches) or sorted(flat) != sorted(by_id) or len(by_id) != len(records):
        raise ValueError("micro_batches must hold every recorded sample exactly once")
    profile = rp.build_profile(profile_id, dispatch=policy.declared_dispatch())
    return [
        item
        for ids in micro_batches
        for item in _score_batch(policy, [by_id[i] for i in ids], profile, grad)
    ]


__all__ = [
    "BOUNDARIES",
    "PRECISION_PREFIX",
    "FlowPolicy",
    "Record",
    "Request",
    "SDEWindow",
    "Score",
    "Transition",
    "rollout",
    "score",
]
