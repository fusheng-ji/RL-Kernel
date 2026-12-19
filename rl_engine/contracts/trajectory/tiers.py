# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Consistency tier an artifact claims: ``bitwise``, ``bounded`` or ``corrected``.

The claim lives in the sealed numerical profile, ``profile["consistency"]``::

    {"tier": "bounded",                       # the weakest stream tier
     "streams": {
         "audio": {"tier": "bitwise"},
         "video": {"tier": "bounded",
                   "bounds": {"velocity": {"rel_l2": 1e-6}, "latent": {"rel_l2": 1e-6}}}}}

* ``bitwise``: every boundary of every step is byte-equal.
* ``bounded``: every boundary names its metrics and their inclusive upper bounds.
* ``corrected``: no bound; the rollout exports what an algorithm-side correction needs, as
  two ordinary boundaries (sealed, chained and kept like any other):

  - :data:`PREV_SAMPLE_MEAN`: the transition mean, before noise;
  - :data:`NOISE_STD_DEV`: the *effective* noise std, one value per sample, so that
    ``prev_sample = mean + std * noise`` (``std_dev_t * sqrt(-dt)`` for the flow SDE,
    ``std_dev_t`` for CPS and dance SDE).

  The names are those of miles_diffusion PR 298 (``rollout_prev_sample_means``,
  ``rollout_noise_std_devs``, per-step lists there, one step per record here) and
  verl-omni issue 1042 (``rollout_prev_sample_mean``). A training replay records its own
  recomputed values under the same two boundary names.

The noise std is a function of the schedule, not of the model, so it must be byte-equal in
every tier and takes no bound. This is an optional field of
``rlkernel.denoising_trajectory.v1``: the seal covers whatever the profile holds, so an
artifact without a claim keeps its bytes and its hash, and :func:`schema.verify
<rl_engine.contracts.trajectory.schema.verify>` checks a claim only where there is one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from rl_engine.contracts.trajectory import digest as dg

PROFILE_KEY = "consistency"
TIERS = ("bitwise", "bounded", "corrected")  # strongest first
PREV_SAMPLE_MEAN = "rollout_prev_sample_mean"
NOISE_STD_DEV = "rollout_noise_std_dev"
# Root mean square over one sample of (mean_c - mean_r) / noise std, the largest sample.
MEAN_OVER_STD = "prev_mean_diff_over_noise_std"
BOUND_METRICS = ("max_abs", "rel_l2", MEAN_OVER_STD)


def weakest(tiers: Sequence[str | None]) -> str | None:
    """The weakest of ``tiers``; ``None`` (no tier reached) is below all of them."""

    return None if None in tiers else max((t for t in tiers if t), key=TIERS.index)


def declare(streams: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Build a claim from per-stream claims; the headline tier is the weakest of them."""

    claim = {s: {k: v for k, v in entry.items()} for s, entry in streams.items()}
    tiers = [entry.get("tier") for entry in claim.values()]
    if not tiers or any(t not in TIERS for t in tiers):
        raise ValueError(f"every stream needs a tier from {TIERS}")
    return {"tier": weakest(tiers), "streams": claim}


def claim_of(artifact: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return artifact["profile"].get(PROFILE_KEY)


def claim_sha256(claim: Mapping[str, Any]) -> str:
    """Digest to publish before a run, so a bound cannot be chosen after it."""

    return dg.json_sha256(claim)


def _validate_bounds(stream: str, bounds: Any, boundaries: Sequence[str]) -> None:
    if not isinstance(bounds, Mapping) or not bounds:
        raise ValueError(f"{stream}: a bounded tier needs a declared bound")
    if NOISE_STD_DEV in bounds:
        raise ValueError(f"{stream}: {NOISE_STD_DEV} is byte-equal in every tier, not bounded")
    expected = [b for b in boundaries if b != NOISE_STD_DEV]
    missing = [b for b in expected if b not in bounds]
    if missing:
        raise ValueError(f"{stream}: no bound declared for {missing}")
    unknown = sorted(set(bounds) - set(expected))
    if unknown:
        raise ValueError(f"{stream}: bound on unknown boundaries {unknown}")
    for boundary, metrics in bounds.items():
        if not isinstance(metrics, Mapping) or not metrics:
            raise ValueError(f"{stream}.{boundary}: a bound must name its metric")
        for metric, value in metrics.items():
            if metric not in BOUND_METRICS:
                raise ValueError(f"{stream}.{boundary}: unknown bound metric {metric!r}")
            if metric == MEAN_OVER_STD and boundary != PREV_SAMPLE_MEAN:
                raise ValueError(f"{stream}.{boundary}: {metric} applies to {PREV_SAMPLE_MEAN}")
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not number or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{stream}.{boundary}: {metric} bound must be finite and > 0")
    if PREV_SAMPLE_MEAN in expected and MEAN_OVER_STD not in bounds[PREV_SAMPLE_MEAN]:
        raise ValueError(f"{stream}: a stochastic step needs a {MEAN_OVER_STD} bound")


def validate_claim(
    claim: Any, *, streams: Sequence[str], boundaries: Sequence[str], rng_kind: str
) -> None:
    """Raise ``ValueError`` unless ``claim`` is complete for this trajectory layout."""

    if not isinstance(claim, Mapping) or set(claim) != {"tier", "streams"}:
        raise ValueError("a consistency claim has exactly the keys 'tier' and 'streams'")
    if not isinstance(claim["streams"], Mapping) or set(claim["streams"]) != set(streams):
        raise ValueError(f"a consistency claim must cover exactly the streams {list(streams)}")
    if (PREV_SAMPLE_MEAN in boundaries) != (NOISE_STD_DEV in boundaries):
        raise ValueError(f"{PREV_SAMPLE_MEAN} and {NOISE_STD_DEV} are exported together")
    for stream, entry in claim["streams"].items():
        tier = entry.get("tier") if isinstance(entry, Mapping) else None
        if tier not in TIERS:
            raise ValueError(f"{stream}: tier must be one of {TIERS}")
        if set(entry) - {"tier", "bounds"}:
            raise ValueError(f"{stream}: unknown keys in the consistency claim")
        if tier == "bounded":
            _validate_bounds(stream, entry.get("bounds"), boundaries)
        elif "bounds" in entry:
            raise ValueError(f"{stream}: a {tier} tier takes no bounds")
        if tier == "corrected":
            if rng_kind == "none":
                raise ValueError(f"{stream}: a deterministic sampler has nothing to correct")
            missing = [b for b in (PREV_SAMPLE_MEAN, NOISE_STD_DEV) if b not in boundaries]
            if missing:
                raise ValueError(f"{stream}: corrected tier without exported fields {missing}")
    expected = weakest([e["tier"] for e in claim["streams"].values()])
    if claim["tier"] != expected:
        raise ValueError(f"headline tier {claim['tier']!r} but the weakest stream is {expected!r}")


__all__ = [
    "BOUND_METRICS",
    "MEAN_OVER_STD",
    "NOISE_STD_DEV",
    "PREV_SAMPLE_MEAN",
    "PROFILE_KEY",
    "TIERS",
    "claim_of",
    "claim_sha256",
    "declare",
    "validate_claim",
    "weakest",
]
