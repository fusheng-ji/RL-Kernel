# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""What a diffusion loss was computed from, for algorithms without a log-prob ratio.

DiffusionNFT and DMD2 train on the final sample ``x0`` of a rollout. They have no old and new
log-prob, so the step-0 ratio gate has nothing to look at: a loss computed from another
sample's ``x0``, another noise draw, another timestep or another weight version is a finite
number like any other. This module records the inputs of the loss so that it can be checked and
computed again.

The record is the optional top-level field ``loss_inputs`` of the *rollout's* artifact
(``rlkernel.denoising_trajectory.v1``, one artifact per sample)::

    {"digest_convention": "rlkernel.tensor.dtype_shape_bytes.v1",
     "rollout_sha256": "<hash of the artifact before this field was added>",
     "algorithm": "diffusion_nft",
     "behaviour_role": "old",
     "terms": [
         {"update": 6,
          "x0": {"image": {"sha256": ..., "shape": ..., "dtype": ...}},
          "rollout_states": {},
          "times": {"train": {"timestep": "0x1.77p+9", "sigma": "0x1.8p-1"}},
          "draws": {"noise": {"sha256": ..., ...}},
          "inputs": {"reward_prob": {"sha256": ..., ...}},
          "weights": {"student": {"version": 5, "sha256": ...},
                      "old": {"version": 4, "sha256": ...},
                      "reference": {"version": 0, "sha256": ...}},
          "outputs": {"old_prediction": {...}, "loss": {...}}}]}

``behaviour_role`` names the role whose weights must be the ones that generated the sample: the
old policy in DiffusionNFT, the student in DMD2. The rollout's side of that comparison is
``metadata.policy`` (``rl_engine.validation.trajectory.policy``), which already holds the
measured version and hash.

``rollout_states`` holds the intermediate states a term restarts from. DMD2 runs the student
again on the rollout's own noisy latent; its entry says after which step (``-1`` is the initial
state).

A term is one loss value of one sample. Record a tensor where the loss consumes it, for this
sample only, in the layout and dtype the rollout recorded: both are part of the digest.

The seal covers the field, and an artifact without it keeps its bytes and its hash.
:mod:`rl_engine.validation.trajectory.loss_replay` checks a record and recomputes its losses.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema

ARTIFACT_KEY = "loss_inputs"
LOSS = "loss"
TENSOR_GROUPS = ("x0", "rollout_states", "draws", "inputs", "outputs")
_RECORD_KEYS = {"digest_convention", "rollout_sha256", "algorithm", "behaviour_role", "terms"}
_TERM_KEYS = {"update", "times", "weights", *TENSOR_GROUPS}


def term_key(term: int, group: str, name: str) -> str:
    """Key of a kept tensor: ``loss.term.group.name``."""

    return f"loss.{term}.{group}.{name}"


def _entry(tensor: Any) -> dict[str, Any]:
    return {
        "sha256": dg.tensor_digest(tensor),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
    }


class LossInputRecorder:
    """Collects the loss terms of one sample; :meth:`attach` adds them to its rollout artifact."""

    def __init__(self, algorithm: str, *, behaviour_role: str, keep_tensors: bool = False) -> None:
        self.algorithm, self.behaviour_role = algorithm, behaviour_role
        self.keep_tensors = keep_tensors
        self.tensors: dict[str, Any] = {}
        self.terms: list[dict[str, Any]] = []

    def add(
        self,
        *,
        update: int,
        x0: Mapping[str, Any],
        times: Mapping[str, tuple[float, float]],
        draws: Mapping[str, Any],
        weights: Mapping[str, tuple[int, str]],
        outputs: Mapping[str, Any],
        inputs: Mapping[str, Any] | None = None,
        rollout_states: Mapping[str, tuple[int, Any]] | None = None,
    ) -> int:
        """Record one term and return its index.

        ``x0`` is keyed by stream, ``times`` holds ``(timestep, sigma)``, ``weights`` holds
        ``(version, sha256)``, ``rollout_states`` holds ``(step, tensor)`` by stream. ``outputs``
        must contain ``"loss"``; the other outputs, such as each model's prediction, locate a
        difference.
        """

        states = dict(rollout_states or {})
        tensors = {
            "x0": dict(x0),
            "rollout_states": {stream: tensor for stream, (_, tensor) in states.items()},
            "draws": dict(draws),
            "inputs": dict(inputs or {}),
            "outputs": dict(outputs),
        }
        term: dict[str, Any] = {
            "update": update,
            "times": {
                name: {"timestep": dg.f32_hex(timestep), "sigma": dg.f32_hex(sigma)}
                for name, (timestep, sigma) in times.items()
            },
            "weights": {
                role: {"version": version, "sha256": sha}
                for role, (version, sha) in weights.items()
            },
        }
        for group, named in tensors.items():
            term[group] = {name: _entry(tensor) for name, tensor in named.items()}
        for stream, (step, _) in states.items():
            term["rollout_states"][stream]["step"] = step
        index = len(self.terms)
        _validate_term(index, term, self.behaviour_role)
        self.terms.append(term)
        if self.keep_tensors:
            for group, named in tensors.items():
                for name, tensor in named.items():
                    self.tensors[term_key(index, group, name)] = tensor.detach().cpu().clone()
        return index

    def attach(self, rollout: Mapping[str, Any]) -> dict[str, Any]:
        """The rollout's artifact with the terms added, sealed again."""

        schema.verify(rollout)
        if ARTIFACT_KEY in rollout:
            raise ValueError("the artifact already has loss inputs")
        record = {
            "digest_convention": dg.CANONICAL,
            "rollout_sha256": rollout["artifact_sha256"],
            "algorithm": self.algorithm,
            "behaviour_role": self.behaviour_role,
            "terms": list(self.terms),
        }
        validate(record)
        return schema.seal_dict({**rollout, ARTIFACT_KEY: record})


def detach(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """The rollout's artifact without the field; it hashes to ``rollout_sha256`` if unchanged."""

    return schema.seal_dict({k: v for k, v in artifact.items() if k != ARTIFACT_KEY})


def _validate_term(index: int, term: Any, behaviour_role: str) -> None:
    where = f"term {index}"
    if not isinstance(term, Mapping) or set(term) != _TERM_KEYS:
        raise ValueError(f"{where} has exactly the keys {sorted(_TERM_KEYS)}")
    if not isinstance(term["update"], int) or isinstance(term["update"], bool):
        raise ValueError(f"{where}: update is an integer")
    for group in (*TENSOR_GROUPS, "times", "weights"):
        if not isinstance(term[group], Mapping):
            raise ValueError(f"{where}: {group} is a mapping")
    for group in TENSOR_GROUPS:
        keys = {"sha256", "shape", "dtype"} | ({"step"} if group == "rollout_states" else set())
        for name, entry in term[group].items():
            if not isinstance(entry, Mapping) or set(entry) != keys:
                raise ValueError(f"{where}: {group}.{name} has exactly the keys {sorted(keys)}")
    for name, time in term["times"].items():
        if not isinstance(time, Mapping) or set(time) != {"timestep", "sigma"}:
            raise ValueError(f"{where}: times.{name} has exactly the keys timestep and sigma")
    for role, weights in term["weights"].items():
        if not isinstance(weights, Mapping) or set(weights) != {"version", "sha256"}:
            raise ValueError(f"{where}: weights.{role} has exactly the keys version and sha256")
    if not term["x0"] or not term["times"]:
        raise ValueError(f"{where} needs x0 and at least one time")
    if LOSS not in term["outputs"]:
        raise ValueError(f"{where} records no loss")
    if behaviour_role not in term["weights"]:
        raise ValueError(f"{where} does not record the weights of {behaviour_role!r}")


def validate(record: Any) -> None:
    """Raise ``ValueError`` unless ``record`` is well formed."""

    if not isinstance(record, Mapping) or set(record) != _RECORD_KEYS:
        raise ValueError(f"loss inputs have exactly the keys {sorted(_RECORD_KEYS)}")
    if record["digest_convention"] != dg.CANONICAL:
        raise ValueError(f"loss inputs use the {dg.CANONICAL} digest")
    if not isinstance(record["terms"], (list, tuple)) or not record["terms"]:
        raise ValueError("loss inputs need at least one term")
    for index, term in enumerate(record["terms"]):
        _validate_term(index, term, record["behaviour_role"])


__all__ = [
    "ARTIFACT_KEY",
    "LOSS",
    "TENSOR_GROUPS",
    "LossInputRecorder",
    "detach",
    "term_key",
    "validate",
]
