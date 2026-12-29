# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sealed denoising-trajectory artifact shared by all diffusion / flow model adapters.

A trajectory is ``x_(k+1) = F(x_k, t_k, condition, noise_k, solver_state_k)`` over one or
more streams (``video``, ``audio``, ...). The artifact records, per step:

* the exact FP32 sigma each stream starts from and moves to (or ``None`` when the source
  recorder did not capture sigmas: absence is explicit, never fabricated);
* the digest of the solver state the step was given (multistep history);
* the digest of every random draw the step consumed (``rng.kind == "none"`` for
  deterministic samplers);
* the digest of each named boundary (``velocity``, ``latent``, ...) per stream, in the
  order a divergence propagates;
* the dispatch witness the adapter reported (which backend/kernel actually ran).

Steps are hash-chained and the whole artifact is sealed, so an edited, truncated or
reordered artifact fails :func:`verify`. The model, solver and numerical profile are part
of the sealed content; :mod:`rl_engine.contracts.trajectory.comparison` refuses to compare
trajectories that were given different inputs.

The profile may claim a consistency tier (:mod:`rl_engine.contracts.trajectory.tiers`). The
field is optional: artifacts without it stay valid, with the same bytes and hash. So is
``condition_inputs`` (:mod:`rl_engine.contracts.trajectory.condition_inputs`), the digests of
what each sample was conditioned on.

The tensors stay outside the artifact. :func:`foreign_tensors` tells whether kept tensors are the
ones it sealed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import tiers

SCHEMA_VERSION = "rlkernel.denoising_trajectory.v1"
# "not_recorded": the source recorder did not capture per-step draws (explicit absence).
RNG_KINDS = ("none", "materialized", "not_recorded")
INITIAL_STEP = -1


def tensor_key(step: int, boundary: str, stream: str) -> str:
    """Key of a kept tensor: ``step.boundary.stream`` (step -1 = initial state)."""

    return f"{step}.{boundary}.{stream}"


def draw_key(step: int, stream: str) -> str:
    return f"{step}.draw.{stream}"


def solver_key(step: int, name: str) -> str:
    return f"{step}.solver.{name}"


@dataclass
class TrajectoryRecorder:
    """Builds an artifact step by step; :meth:`seal` returns the immutable dict.

    ``boundaries`` is the per-step comparison order; ``state_boundary`` names the one that
    is the next step's state. ``keep_tensors`` keeps CPU copies for metrics and replay.
    """

    streams: Sequence[str]
    boundaries: Sequence[str]
    state_boundary: str
    initial_state: Mapping[str, Any]
    sigma_grids: Mapping[str, Sequence[float]] | None
    num_steps: int
    model: Mapping[str, Any]
    solver: Mapping[str, Any]
    profile: Mapping[str, Any]
    rng_kind: str = "materialized"
    label: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    keep_tensors: bool = False
    condition_inputs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        self.streams = tuple(self.streams)
        self.boundaries = tuple(self.boundaries)
        if not self.streams or len(set(self.streams)) != len(self.streams):
            raise ValueError("streams must be non-empty and unique")
        if not self.boundaries or len(set(self.boundaries)) != len(self.boundaries):
            raise ValueError("boundaries must be non-empty and unique")
        if self.state_boundary not in self.boundaries:
            raise ValueError(f"state_boundary {self.state_boundary!r} is not a boundary")
        if "draw" in self.boundaries or "solver" in self.boundaries:
            raise ValueError("'draw' and 'solver' are reserved boundary names")
        if self.rng_kind not in RNG_KINDS:
            raise ValueError(f"rng_kind must be one of {RNG_KINDS}")
        if self.num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if tiers.PROFILE_KEY in self.profile:
            tiers.validate_claim(
                self.profile[tiers.PROFILE_KEY],
                streams=self.streams,
                boundaries=self.boundaries,
                rng_kind=self.rng_kind,
            )
        if self.condition_inputs is not None:
            cond.validate(self.condition_inputs)
        if set(self.initial_state) != set(self.streams):
            raise ValueError(f"initial_state must cover exactly {self.streams}")
        self.grids: dict[str, list[str]] | None = None
        if self.sigma_grids is not None:
            if set(self.sigma_grids) != set(self.streams):
                raise ValueError(f"sigma_grids must cover exactly {self.streams}")
            self.grids = {s: [dg.f32_hex(v) for v in self.sigma_grids[s]] for s in self.streams}
            if any(len(g) != self.num_steps + 1 for g in self.grids.values()):
                raise ValueError("every sigma grid needs num_steps + 1 entries")
        self.initial = {s: dg.describe(self.initial_state[s]) for s in self.streams}
        self.records: list[dict[str, Any]] = []
        self.tensors: dict[str, Any] = {}
        if self.keep_tensors:
            for s in self.streams:
                self.tensors[tensor_key(INITIAL_STEP, self.state_boundary, s)] = (
                    self.initial_state[s].detach().cpu().clone()
                )

    def record_step(
        self,
        index: int,
        *,
        outputs: Mapping[str, Mapping[str, Any]],
        draws: Mapping[str, Any] | None = None,
        solver_state: Mapping[str, Any] | None = None,
        dispatch: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Record step ``index`` (consecutive from 0).

        ``outputs[boundary][stream]`` are the step's tensors; ``draws[stream]`` the random
        draws it consumed; ``solver_state`` the history it was given; ``dispatch`` what ran.
        """

        if index != len(self.records):
            raise ValueError(f"expected step {len(self.records)}, got {index}")
        if index >= self.num_steps:
            raise ValueError(f"trajectory has only {self.num_steps} steps")
        if set(outputs) != set(self.boundaries):
            raise ValueError(f"outputs must cover exactly {self.boundaries}")
        for boundary in self.boundaries:
            if set(outputs[boundary]) != set(self.streams):
                raise ValueError(f"{boundary} must cover exactly {self.streams}")
        draws = dict(draws or {})
        if self.rng_kind != "materialized" and draws:
            raise ValueError(f"rng_kind {self.rng_kind!r} trajectories record no draws")
        if not set(draws) <= set(self.streams):
            raise ValueError(f"draws must be keyed by streams {self.streams}")
        solver_state = dict(solver_state or {})
        body: dict[str, Any] = {
            "index": index,
            "sigma": (
                None if self.grids is None else {s: self.grids[s][index] for s in self.streams}
            ),
            "sigma_next": (
                None if self.grids is None else {s: self.grids[s][index + 1] for s in self.streams}
            ),
            "solver_state": {name: dg.describe(t) for name, t in solver_state.items()},
            "draws": {s: dg.describe(t) for s, t in sorted(draws.items())},
            "digests": {
                b: {s: dg.tensor_digest(outputs[b][s]) for s in self.streams}
                for b in self.boundaries
            },
            "dispatch": dict(sorted((dispatch or {}).items())),
        }
        previous = self.records[-1]["chain_sha256"] if self.records else dg.GENESIS
        body["chain_sha256"] = dg.chain(previous, body)
        self.records.append(body)
        if self.keep_tensors:
            for b in self.boundaries:
                for s in self.streams:
                    self.tensors[tensor_key(index, b, s)] = outputs[b][s].detach().cpu().clone()
            for s, t in draws.items():
                self.tensors[draw_key(index, s)] = t.detach().cpu().clone()
            for name, t in solver_state.items():
                self.tensors[solver_key(index, name)] = t.detach().cpu().clone()
        return body

    def seal(self) -> dict[str, Any]:
        if len(self.records) != self.num_steps:
            raise ValueError(f"recorded {len(self.records)} of {self.num_steps} steps")
        artifact: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "digest_convention": dg.CANONICAL,
            "label": self.label,
            "streams": list(self.streams),
            "boundaries": list(self.boundaries),
            "state_boundary": self.state_boundary,
            "num_steps": self.num_steps,
            "model": dict(self.model),
            "solver": dict(self.solver),
            "profile": dict(self.profile),
            "rng": {"kind": self.rng_kind},
            "sigma_grids": self.grids,
            "initial_state": self.initial,
            "metadata": dict(self.metadata),
            "step_records": list(self.records),
            "final_state_sha256": dict(self.records[-1]["digests"][self.state_boundary]),
        }
        if self.condition_inputs is not None:
            artifact[cond.ARTIFACT_KEY] = dict(self.condition_inputs)
        artifact["artifact_sha256"] = dg.json_sha256(artifact)
        return artifact


def verify(artifact: Mapping[str, Any]) -> None:
    """Fail closed unless the artifact is internally consistent and sealed."""

    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported trajectory schema {artifact.get('schema_version')!r}")
    body = {k: v for k, v in artifact.items() if k != "artifact_sha256"}
    if artifact.get("artifact_sha256") != dg.json_sha256(body):
        raise ValueError("artifact_sha256 does not match the content")
    if artifact["digest_convention"] != dg.CANONICAL:
        raise ValueError(f"unknown digest convention {artifact['digest_convention']!r}")
    streams = list(artifact["streams"])
    if not streams or not artifact["boundaries"] or artifact["num_steps"] < 1:
        raise ValueError("the artifact records nothing: it needs a stream, a boundary and a step")
    if tiers.PROFILE_KEY in artifact["profile"]:
        tiers.validate_claim(
            artifact["profile"][tiers.PROFILE_KEY],
            streams=streams,
            boundaries=artifact["boundaries"],
            rng_kind=artifact["rng"]["kind"],
        )
    if cond.ARTIFACT_KEY in artifact:
        cond.validate(artifact[cond.ARTIFACT_KEY])
    steps = artifact["num_steps"]
    records = artifact["step_records"]
    if len(records) != steps:
        raise ValueError("step_records length differs from num_steps")
    grids = artifact["sigma_grids"]
    if grids is not None:
        for stream in streams:
            grid = [dg.f32_from_hex(v) for v in grids[stream]]
            if len(grid) != steps + 1:
                raise ValueError(f"{stream}: sigma grid needs num_steps + 1 entries")
            if any(b > a for a, b in zip(grid, grid[1:])):
                raise ValueError(f"{stream}: sigma grid is not non-increasing")
    previous = dg.GENESIS
    for index, record in enumerate(records):
        if record["index"] != index:
            raise ValueError(f"step {index}: out-of-order record {record['index']}")
        if grids is not None:
            for stream in streams:
                if record["sigma"][stream] != grids[stream][index]:
                    raise ValueError(f"step {index}: sigma disagrees with the grid")
                if record["sigma_next"][stream] != grids[stream][index + 1]:
                    raise ValueError(f"step {index}: sigma_next disagrees with the grid")
        if artifact["rng"]["kind"] != "materialized" and record["draws"]:
            raise ValueError(f"step {index}: draws recorded without materialized rng")
        digests = record["digests"]
        if set(digests) != set(artifact["boundaries"]) or any(
            set(by_stream) != set(streams) for by_stream in digests.values()
        ):
            raise ValueError(f"step {index}: digests must cover every boundary and stream")
        body = {k: v for k, v in record.items() if k != "chain_sha256"}
        if record["chain_sha256"] != dg.chain(previous, body):
            raise ValueError(f"step {index}: hash chain broken")
        previous = record["chain_sha256"]
    if artifact["final_state_sha256"] != records[-1]["digests"][artifact["state_boundary"]]:
        raise ValueError("final_state_sha256 differs from the last step")


def seal_dict(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Seal an artifact with an added or changed field (recomputes chain and artifact hash)."""

    out = {k: v for k, v in artifact.items() if k != "artifact_sha256"}
    previous = dg.GENESIS
    records = []
    for record in out["step_records"]:
        body = {k: v for k, v in record.items() if k != "chain_sha256"}
        body["chain_sha256"] = dg.chain(previous, body)
        previous = body["chain_sha256"]
        records.append(body)
    out["step_records"] = records
    out["final_state_sha256"] = dict(records[-1]["digests"][out["state_boundary"]])
    out["artifact_sha256"] = dg.json_sha256(out)
    verify(out)
    return out


def sealed_digests(artifact: Mapping[str, Any]) -> dict[str, str]:
    """The digest of every tensor the artifact refers to, by the key a recorder keeps it under."""

    out = {
        tensor_key(INITIAL_STEP, artifact["state_boundary"], s): d["sha256"]
        for s, d in artifact["initial_state"].items()
    }
    for record in artifact["step_records"]:
        k = record["index"]
        for boundary, by_stream in record["digests"].items():
            out.update({tensor_key(k, boundary, s): sha for s, sha in by_stream.items()})
        out.update({draw_key(k, s): d["sha256"] for s, d in record["draws"].items()})
        out.update({solver_key(k, n): d["sha256"] for n, d in record["solver_state"].items()})
    return out


def foreign_tensors(artifact: Mapping[str, Any], tensors: Mapping[str, Any]) -> list[str]:
    """Keys of kept tensors whose bytes are not the ones the artifact sealed."""

    return [
        key
        for key, sha in sealed_digests(artifact).items()
        if key in tensors and dg.tensor_digest(tensors[key]) != sha
    ]


__all__ = [
    "INITIAL_STEP",
    "RNG_KINDS",
    "SCHEMA_VERSION",
    "TrajectoryRecorder",
    "draw_key",
    "foreign_tensors",
    "seal_dict",
    "sealed_digests",
    "solver_key",
    "tensor_key",
    "verify",
]
