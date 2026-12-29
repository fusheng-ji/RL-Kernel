# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Policy staleness and numerical mismatch, reported separately and by version lag.

A trainer at version ``n`` scores a sample generated at version ``v``. What it sees is the sum of
two effects that need different remedies. Both are measured on the recorded states:

=============  ==============  ===============  ============================================
part           old side        new side         meaning
=============  ==============  ===============  ============================================
``numerical``  the record      version ``v``    same weights: kernels, batch shape, precision
``staleness``  version ``v``   version ``n``    same kernels: the policy moved
``observed``   the record      version ``n``    what the trainer sees
=============  ==============  ===============  ============================================

The numerical part is **judged**: every recomputed bit must equal the record, at every lag. At
lag 0 the other two parts must be zero as well, because nothing moved. The staleness part is
**reported**, never judged: it is a property of the training run, not an error.

Metrics, per sample, step and stream, at the steps that add noise:

* ``log_prob_difference``: ``new - old`` of the FP32 log-prob the trainer uses;
* ``ratio``: ``exp(log_prob_difference)`` in FP32;
* ``kl``: ``KL(old || new)`` of the two Gaussian transitions, ``mean((mean_new - mean_old)^2) /
  (2 std^2)``, in nats per latent element. Both sides have the same ``std``.

A CPS log-prob is ``-mean((x - mean)^2)`` without the ``1 / (2 std^2)`` factor. ``ratio`` is then
the recipe's importance ratio and not the density ratio, and ``kl``, which has the factor and does
not depend on the drawn ``x``, cannot be computed from it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from rl_engine.contracts.trajectory import schema
from rl_engine.contracts.trajectory.comparison import undeclared_dispatch
from rl_engine.validation.trajectory.policy import BOUNDARIES, Record, Score, Transition, score
from rl_engine.validation.trajectory.versioned import (
    LoraSnapshotStore,
    VersionedPolicy,
    admit,
    micro_batches,
    restoring,
)

STALENESS_SCHEMA = "rlkernel.version_staleness.v1"
METRICS = ("log_prob_difference", "ratio", "kl")
PARTS = ("numerical", "staleness", "observed")


def metrics(
    old: Mapping[str, torch.Tensor], new: Mapping[str, torch.Tensor], std: float
) -> dict[str, float]:
    """:data:`METRICS` of one transition; each side holds ``mean`` and ``log_prob``."""

    difference = new["log_prob"].cpu() - old["log_prob"].cpu()
    moved = new["mean"].cpu().double() - old["mean"].cpu().double()
    return {
        "log_prob_difference": float(difference),
        "ratio": float(torch.exp(difference)),
        "kl": float(moved.square().mean()) / (2.0 * std * std),
    }


def summarize(rows: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """``mean``, ``min``, ``max`` of each metric, and ``mean_abs`` of the signed one."""

    out: dict[str, Any] = {}
    for name in METRICS:
        values = [r[name] for r in rows]
        out[name] = {
            "mean": math.fsum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }
    differences = [abs(r["log_prob_difference"]) for r in rows]
    out["log_prob_difference"]["mean_abs"] = math.fsum(differences) / len(differences)
    return out


def is_zero(row: Mapping[str, float]) -> bool:
    return row["log_prob_difference"] == 0.0 and row["ratio"] == 1.0 and row["kl"] == 0.0


def _side(tensors: Mapping[str, Any], step: int, stream: str) -> dict[str, torch.Tensor]:
    return {b: tensors[schema.tensor_key(step, b, stream)] for b in ("mean", "log_prob")}


def _differing(item: Score) -> int:
    """(step, stream) pairs of a same-version recompute with any bit different from the record."""

    pairs = zip(item.record.artifact["step_records"], item.candidate["step_records"])
    return sum(
        any(a["digests"][b][s] != c["digests"][b][s] for b in BOUNDARIES)
        for a, c in pairs
        for s in item.record.artifact["streams"]
    )


def _own_problems(item: Score) -> list[str]:
    """Why a same-version recompute did not repeat the record: other inputs, kernels or bits."""

    sample = item.record.sample_id
    return [f"sample {sample}, own version: {why}" for why in item.report["reasons"]]


def _latest_problems(item: Score) -> list[str]:
    """Undeclared kernels in a recompute with other weights, whose bits differ rightly."""

    return [
        f"sample {item.record.sample_id}, latest version, step {r['index']}: ran {r['dispatch']}"
        for r in undeclared_dispatch(item.candidate)
    ]


def _rows(
    transition: Transition, record: Record, lag: int, own: Score, latest: Score
) -> list[dict[str, Any]]:
    policy = record.policy
    grids = {  # stored as float hex
        s: [float.fromhex(x) for x in g] for s, g in record.artifact["sigma_grids"].items()
    }
    level = policy["sde_window"]["noise_level"]
    out = []
    for step, meta in enumerate(policy["steps"]):
        if not meta["stochastic"]:
            continue
        for stream in record.artifact["streams"]:
            std = transition.std(grids[stream], step, level)
            recorded, at_own, at_latest = (
                _side(t, step, stream) for t in (record.tensors, own.tensors, latest.tensors)
            )
            out.append(
                {
                    "sample_id": record.sample_id,
                    "version": policy["version"],
                    "lag": lag,
                    "step": step,
                    "stream": stream,
                    "numerical": metrics(recorded, at_own, std),
                    "staleness": metrics(at_own, at_latest, std),
                    "observed": metrics(recorded, at_latest, std),
                }
            )
    return out


def version_staleness(
    policy: VersionedPolicy,
    records: Sequence[Record],
    store: LoraSnapshotStore,
    *,
    profile_id: str,
    micro_batch: int = 1,
    grad: bool = False,
) -> dict[str, Any]:
    """Score every record at its own and at the newest version (module docstring).

    The verdict passes only if no record was refused, every same-version recompute has the
    recorded inputs, kernels and bits, no recompute ran an undeclared kernel, and lag 0 shows no
    change at all. ``problems`` of a lag says what did. ``transitions`` holds the single values.
    """

    accepted, refused = admit(records, store)
    latest = store.get(store.latest)
    transitions: list[dict[str, Any]] = []
    differing: dict[int, int] = {}
    own_problems: dict[int, list[str]] = {}
    latest_problems: dict[int, list[str]] = {}
    with restoring(policy):
        for version, (snapshot, group) in accepted.items():
            batches, lag = micro_batches(group, micro_batch), latest.version - version
            policy.install(snapshot)
            own = score(policy, group, batches, profile_id=profile_id, grad=grad)
            # Also a forward of its own at lag 0: there it shows that the recompute repeats.
            policy.install(latest)
            new = score(policy, group, batches, profile_id=profile_id, grad=grad)
            differing[lag] = sum(_differing(item) for item in own)
            own_problems[lag] = [p for item in own for p in _own_problems(item)]
            latest_problems[lag] = [p for item in new for p in _latest_problems(item)]
            for a, b in zip(own, new):
                transitions += _rows(policy.transition, a.record, lag, a, b)

    lags: dict[str, Any] = {}
    for lag in sorted(differing):
        rows = [r for r in transitions if r["lag"] == lag]
        entry: dict[str, Any] = {
            "version": latest.version - lag,
            "samples": len(accepted[latest.version - lag][1]),
            "transitions_with_noise": len(rows),
            "numerical_bitwise_differing": differing[lag],
            "problems": own_problems[lag] + latest_problems[lag],
            "numerical_exact": not differing[lag]
            and not own_problems[lag]
            and bool(rows)
            and all(is_zero(r["numerical"]) for r in rows),
        }
        if rows:
            entry.update({part: summarize([r[part] for r in rows]) for part in PARTS})
        lags[str(lag)] = entry
    still = [r for r in transitions if r["lag"] == 0]
    same_version_zero = all(is_zero(r[p]) for r in still for p in PARTS) if still else None
    exact = bool(lags) and all(e["numerical_exact"] for e in lags.values())
    passed = exact and not refused and same_version_zero is not False
    return {
        "schema_version": STALENESS_SCHEMA,
        "verdict": "pass" if passed and not any(latest_problems.values()) else "fail",
        "latest_version": latest.version,
        "numerical_exact": exact,
        "same_version_zero": same_version_zero,
        "refused": refused,
        "lags": lags,
        "transitions": transitions,
    }


__all__ = ["METRICS", "PARTS", "STALENESS_SCHEMA", "metrics", "summarize", "version_staleness"]
