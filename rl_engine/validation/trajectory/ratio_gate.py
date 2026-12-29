# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Step-0 importance-ratio gate for diffusion policies.

Before the first optimizer step the training policy *is* the rollout policy, so
``exp(new_logp - old_logp)`` must be exactly 1 for every sample, step and modality. The gate
recomputes recorded trajectories (:func:`~rl_engine.validation.trajectory.policy.score`) in the
training batch shapes and passes only when

* every ratio equals 1, and
* velocity, mean, log-prob and re-drawn latent are bitwise the recorded ones. A ratio of 1
  alone is not enough: ``exp`` of a tiny difference rounds to 1, and the log-prob of a
  several-thousand-element latent can hide a changed element.

There is no tolerance. The report lists **every** violated condition, not the first:

==================  =======================================================================
``artifact``        a record is unsealed, malformed, or its tensors do not match its digests
``inputs``          model, policy weights, solver, SDE window, grid, draws or state differ
``kernel_selection``the two sides declare different kernels
``precision``       the two sides declare, or a step ran, a different dtype
``hidden_fallback`` a step ran another kernel than its side declared
``batch_shape``     a difference disappears when the rollout's own batch is recomputed
``ratio``           ``exp(new - old) != 1``
``hidden_by_ratio`` the ratio is 1 but some recomputed bits differ
``vacuous``         a record has no step with a real probability, so a ratio proves nothing
==================  =======================================================================

``batch_shape`` is measured, not inferred: the failing samples are recomputed once more in the
recorded batch composition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import schema
from rl_engine.contracts.trajectory.policy_record import (
    POLICY_SCHEMA,
    SnapshotRefused,
    policy_of,
    sample_id_of,
)
from rl_engine.validation.trajectory.policy import (
    BOUNDARIES,
    PRECISION_PREFIX,
    FlowPolicy,
    Record,
    Score,
    score,
)

GATE_SCHEMA = "rlkernel.step0_ratio_gate.v1"
_POLICY_KEYS = {"schema", "version_lag", "base_sha256", "sample_id", "sde_window", "batch"}
_STEP_KEYS = {"stochastic", "mean_sha256", "log_prob_sha256"}


class _Conditions:
    """Violated conditions, merged by kind and detail over samples and steps."""

    def __init__(self) -> None:
        self._held: dict[tuple[str, str], dict[str, set[Any]]] = {}

    def add(self, kind: str, detail: str, sample: Any, step: int | None = None) -> None:
        entry = self._held.setdefault((kind, detail), {"samples": set(), "steps": set()})
        entry["samples"].add(sample)
        if step is not None:
            entry["steps"].add(step)

    def to_list(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": kind,
                "detail": detail,
                "samples": sorted(e["samples"], key=lambda s: (s is None, s)),
                "steps": sorted(e["steps"]),
            }
            for (kind, detail), e in self._held.items()
        ]


def record_problems(record: Record) -> list[str]:
    """Why a record cannot be trusted: its seal, its policy metadata, its tensors' digests."""

    artifact = record.artifact
    try:
        schema.verify(artifact)
        policy = policy_of(artifact)
    except (KeyError, TypeError, ValueError, SnapshotRefused) as exc:
        return [f"artifact invalid: {exc}"]
    missing = sorted(_POLICY_KEYS - set(policy))
    if missing:
        return [f"metadata.policy has no {missing}"]
    if policy["schema"] != POLICY_SCHEMA:
        return [f"policy schema {policy['schema']!r}"]
    if not isinstance(policy["sample_id"], int):
        return ["metadata.policy.sample_id is not an integer"]
    kept = record.tensors
    problems = [f"tensor {k} is missing" for k in schema.sealed_digests(artifact) if k not in kept]
    for key in schema.foreign_tensors(artifact, kept):
        problems.append(f"tensor {key} does not match its recorded digest")
    if len(policy["steps"]) != artifact["num_steps"]:
        return problems + ["policy metadata does not cover every step"]
    for rec, meta in zip(artifact["step_records"], policy["steps"]):
        if not _STEP_KEYS <= set(meta):
            problems.append(f"step {rec['index']}: the policy metadata is incomplete")
            continue
        for name in ("mean", "log_prob"):
            if meta[f"{name}_sha256"] != rec["digests"][name]:
                problems.append(f"step {rec['index']}: {name} digest differs from the policy's")
        for stream, text in meta.get("log_prob", {}).items():
            held = kept.get(schema.tensor_key(rec["index"], "log_prob", stream))
            if held is None or float(held).hex() != text:
                problems.append(f"step {rec['index']}: {stream} log_prob differs from the policy's")
    return problems


def _dispatch_kind(key: str, default: str) -> str:
    return "precision" if key.startswith(PRECISION_PREFIX) else default


def _dispatch_conditions(found: _Conditions, item: Score) -> None:
    sid = item.record.sample_id
    sides = {"rollout": item.record.artifact, "training": item.candidate}
    declared = {side: a["profile"]["dispatch"] or {} for side, a in sides.items()}
    for key in sorted(set(declared["rollout"]) | set(declared["training"])):
        old, new = declared["rollout"].get(key), declared["training"].get(key)
        if old != new:
            found.add(
                _dispatch_kind(key, "kernel_selection"),
                f"{key}: rollout declares {old}, training declares {new}",
                sid,
            )
    for side, artifact in sides.items():
        for rec in artifact["step_records"]:
            for key in sorted(set(declared[side]) | set(rec["dispatch"])):
                want, ran = declared[side].get(key), rec["dispatch"].get(key)
                if want != ran:
                    found.add(
                        _dispatch_kind(key, "hidden_fallback"),
                        f"{key}: {side} declares {want}, the step ran {ran}",
                        sid,
                        rec["index"],
                    )


def _differences(item: Score) -> list[dict[str, Any]]:
    """Every (step, stream) whose recomputed boundaries differ from the record."""

    ref, cand = item.record.artifact, item.candidate
    out = []
    for a, b in zip(ref["step_records"], cand["step_records"]):
        k = a["index"]
        for stream in ref["streams"]:
            old = item.record.tensors[schema.tensor_key(k, "log_prob", stream)]
            new = item.tensors[schema.tensor_key(k, "log_prob", stream)]
            ratio = torch.exp(new - old)
            boundaries = [
                name
                for name in BOUNDARIES
                if a["digests"][name][stream] != b["digests"][name][stream]
            ]
            ratio_is_one = bool((ratio == 1.0).all())
            if ratio_is_one and not boundaries:
                continue
            out.append(
                {
                    "sample_id": item.record.sample_id,
                    "step": k,
                    "stream": stream,
                    "boundaries": boundaries,
                    "ratio": float(ratio),
                    "ratio_is_one": ratio_is_one,
                    "log_prob_old": float(old),
                    "log_prob_new": float(new),
                }
            )
    return out


def _first(
    differences: Sequence[Mapping[str, Any]], streams: Sequence[str]
) -> dict[str, Any] | None:
    """The earliest divergence: smallest step, then the boundary computed first."""

    def rank(d: Mapping[str, Any]) -> tuple[int, int, int, int]:
        boundary = BOUNDARIES.index(d["boundaries"][0]) if d["boundaries"] else len(BOUNDARIES)
        return d["step"], boundary, d["sample_id"], list(streams).index(d["stream"])

    if not differences:
        return None
    d = min(differences, key=rank)
    return {
        "step": d["step"],
        "boundary": d["boundaries"][0] if d["boundaries"] else "ratio",
        "stream": d["stream"],
        "sample_id": d["sample_id"],
    }


def ratio_gate(
    policy: FlowPolicy,
    records: Sequence[Record],
    micro_batches: Sequence[Sequence[int]],
    *,
    profile_id: str,
    grad: bool = False,
) -> dict[str, Any]:
    """Recompute ``records`` with ``policy`` in ``micro_batches`` and judge them (module doc)."""

    found = _Conditions()
    report: dict[str, Any] = {
        "schema_version": GATE_SCHEMA,
        "verdict": "fail",
        "samples": len(records),
        "training_batches": [list(b) for b in micro_batches],
        "training_autograd": grad,
    }
    for record in records:
        for problem in record_problems(record):
            found.add("artifact", problem, sample_id_of(record.artifact))
    if not records:
        found.add("vacuous", "there is no record to judge", None)
    if found.to_list():  # a record that is not what it says cannot be judged
        return {**report, "conditions": found.to_list(), "first_divergence": None}

    recorded = {tuple(r.policy["batch"]["sample_ids"]) for r in records}
    report["rollout_batches"] = sorted(recorded)
    scores = score(policy, records, micro_batches, profile_id=profile_id, grad=grad)
    differences: list[dict[str, Any]] = []
    scored = transitions = 0
    ratios: list[float] = []
    for item in scores:
        sid = item.record.sample_id
        streams = item.record.artifact["streams"]
        for problem in cmp.input_mismatches(item.record.artifact, item.candidate):
            found.add("inputs", problem, sid)
        _dispatch_conditions(found, item)
        real = sum(bool(m["stochastic"]) for m in item.record.policy["steps"])
        scored += real * len(streams)
        transitions += item.record.artifact["num_steps"] * len(streams)
        if not real:
            found.add("vacuous", "no step has a non-zero noise level", sid)
        for d in _differences(item):
            differences.append(d)
            if not d["ratio_is_one"]:
                found.add("ratio", f"{d['stream']}: exp(new - old) != 1", sid, d["step"])
                ratios.append(d["ratio"])
            else:
                found.add(
                    "hidden_by_ratio",
                    f"{d['stream']}: ratio is 1 but {', '.join(d['boundaries'])} differ",
                    sid,
                    d["step"],
                )

    attribution: dict[str, Any] | None = None
    held = {r.sample_id for r in records}
    if differences and recorded != {tuple(b) for b in micro_batches}:
        if all(set(ids) <= held for ids in recorded):
            batches = [list(b) for b in recorded]
            same = score(policy, records, batches, profile_id=profile_id, grad=grad)
            left = {(d["sample_id"], d["step"], d["stream"]) for s in same for d in _differences(s)}
            gone = [d for d in differences if (d["sample_id"], d["step"], d["stream"]) not in left]
            for d in gone:
                size = next(len(b) for b in micro_batches if d["sample_id"] in b)
                found.add(
                    "batch_shape",
                    f"{d['stream']}: equal in the rollout batch, different in a batch of {size}",
                    d["sample_id"],
                    d["step"],
                )
            attribution = {"explained_by_batch_shape": len(gone), "of": len(differences)}
        else:
            attribution = {"not_run": "the rollout batch is not fully among the records"}

    conditions = found.to_list()
    same_bits = all(s.report["verdict"] == "pass" for s in scores)
    report.update(
        {
            "verdict": "pass" if same_bits and not conditions else "fail",
            "transitions": transitions,
            "transitions_with_noise": scored,
            "ratio_not_one": sum(not d["ratio_is_one"] for d in differences),
            "bitwise_differing": len(differences),
            "ratio_range": [min(ratios + [1.0]), max(ratios + [1.0])],
            "max_abs_log_prob_difference": max(
                (abs(d["log_prob_new"] - d["log_prob_old"]) for d in differences), default=0.0
            ),
            "first_divergence": _first(differences, policy.streams),
            "conditions": conditions,
            "batch_shape_attribution": attribution,
            "differences": differences,
        }
    )
    return report


__all__ = ["GATE_SCHEMA", "ratio_gate", "record_problems"]
