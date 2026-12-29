# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check the consistency tier a rollout claims (:mod:`~rl_engine.contracts.trajectory.tiers`)
against a replay, and report the highest tier the pair reaches (``rlkernel.trajectory_tier.v1``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import schema, tiers
from rl_engine.contracts.trajectory.comparison import compare, undeclared_dispatch

TIER_REPORT_SCHEMA = "rlkernel.trajectory_tier.v1"


def _per_sample(std: Any, like: Any) -> Any:
    """Noise std (one value, or one per sample) as FP64, broadcastable to ``like``."""

    if std.numel() == 1:
        return std.double().reshape(())
    if like.ndim and std.numel() == like.shape[0]:
        return std.double().reshape(-1, *[1] * (like.ndim - 1))
    raise ValueError("needs one value per sample")


def _mean_over_std(ref: Any, cand: Any, std: Any) -> float:
    """Largest per-sample RMS of ``(cand - ref) / std``; a sample with zero std gives 0."""

    import torch

    scale = _per_sample(std, ref)
    diff = cand.double() - ref.double()
    ratio = torch.where(scale > 0, diff / scale, torch.zeros_like(diff))
    return float(ratio.reshape(ratio.shape[0] if ratio.ndim else 1, -1).pow(2).mean(1).sqrt().max())


def _correction_problem(
    reference: Mapping[str, Any],
    index: int,
    stream: str,
    ref_t: Mapping[str, Any],
    cand_t: Mapping[str, Any],
) -> tuple[str, str] | None:
    """``(boundary, why)`` when one step's exported correction fields are unusable."""

    import torch

    mean_key = schema.tensor_key(index, tiers.PREV_SAMPLE_MEAN, stream)
    std_key = schema.tensor_key(index, tiers.NOISE_STD_DEV, stream)
    state_key = schema.tensor_key(index, reference["state_boundary"], stream)
    for key, boundary in (
        (mean_key, tiers.PREV_SAMPLE_MEAN),
        (std_key, tiers.NOISE_STD_DEV),
        (state_key, reference["state_boundary"]),
    ):
        for side, tensors in (("rollout", ref_t), ("replay", cand_t)):
            if key not in tensors:
                return boundary, f"{side} exports no tensor"
            if not bool(torch.isfinite(tensors[key]).all()):
                return boundary, f"{side} value is not finite"
    mean, std, state = ref_t[mean_key], ref_t[std_key], ref_t[state_key]
    if mean.shape != state.shape or cand_t[mean_key].shape != state.shape:
        return tiers.PREV_SAMPLE_MEAN, "shape differs from the state"
    try:
        scale = _per_sample(std, state)
    except ValueError as exc:
        return tiers.NOISE_STD_DEV, str(exc)
    if bool((scale < 0).any()):
        return tiers.NOISE_STD_DEV, "negative"
    draw = ref_t.get(schema.draw_key(index, stream))
    if draw is None and reference["rng"]["kind"] != "not_recorded" and bool((scale > 0).any()):
        return reference["state_boundary"], "the rollout exports no draw to check the state with"
    if draw is not None:
        # The fields must explain the sampled state: prev_sample = mean + std * noise, up to
        # the rounding of one product, one sum and one cast in the coarsest dtype involved.
        eps = max(torch.finfo(t.dtype).eps for t in (mean, std, state, draw))
        noise = scale * draw.double()
        slack = 2 * eps * (mean.double().abs() + noise.abs())
        if bool(((state.double() - mean.double() - noise).abs() > slack).any()):
            return tiers.PREV_SAMPLE_MEAN, "mean + std * noise is not the sampled state"
    return None


def _refusals(
    claim: Mapping[str, Any] | None,
    sides: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    expected_claim_sha256: str | None,
) -> list[str]:
    """Why these are not the claimed artifacts, conditions, execution or tensors."""

    out = []
    published = None if claim is None else tiers.claim_sha256(claim)
    if claim is not None:
        ref_claim, cand_claim = (tiers.claim_of(sides[s][0]) for s in ("reference", "candidate"))
        if cand_claim is not None and cand_claim != claim:
            out.append("rollout and replay claim different tiers or bounds")
        if ref_claim is None and expected_claim_sha256 is None:
            out.append("only the replay claims a tier, and no claim digest was published")
    if expected_claim_sha256 is not None and published != expected_claim_sha256:
        out.append("the claim is not the one published before the run")
    for side, (artifact, tensors) in sides.items():
        if claim is not None:
            for why in tiers.outside_conditions(claim, artifact["profile"]):
                out.append(f"{side} ran outside the declared conditions: {why}")
        foreign = schema.foreign_tensors(artifact, tensors)
        if foreign:
            out.append(f"{side} tensors are not the sealed ones: {foreign[:3]}")
        steps = [r["index"] for r in undeclared_dispatch(artifact)]
        if steps:
            out.append(f"{side} did not run the declared dispatch at steps {steps}")
    return out


def _bound_violation(
    bounds: Mapping[str, float], got: Mapping[str, Any], values: Mapping[str, float], no_noise: bool
) -> dict[str, Any] | None:
    """The first declared bound of one boundary that a differing entry breaks."""

    if not values or got["nonfinite_reference"] or got["nonfinite_candidate"]:
        return {"why": "not measurable or not finite"}
    for metric, limit in bounds.items():
        if metric == tiers.MEAN_OVER_STD and no_noise:
            continue  # undefined at zero std; the state's own bound covers the step
        value = values.get(metric)
        if value is None or not value <= limit:
            return {"metric": metric, "value": value, "bound": limit}
    return None


def _judge_stream(
    stream: str,
    reference: Mapping[str, Any],
    steps: list[dict[str, Any]],
    bounds: Mapping[str, Mapping[str, float]],
    mode: str,
    ref_t: Mapping[str, Any],
    cand_t: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[int]]:
    """``(tier -> first failure, largest error per boundary and metric, steps without noise)``."""

    failures: dict[str, dict[str, Any]] = {}
    measured: dict[str, dict[str, dict[str, Any]]] = {}
    zero_std: list[int] = []
    boundaries = reference["boundaries"]
    has_correction = {tiers.PREV_SAMPLE_MEAN, tiers.NOISE_STD_DEV} <= set(boundaries)

    def fail(tier: str, step: int, boundary: str, **why: Any) -> None:
        failures.setdefault(tier, {"step": step, "boundary": boundary, "stream": stream, **why})

    for step in steps:
        index = step["step"]
        std = ref_t.get(schema.tensor_key(index, tiers.NOISE_STD_DEV, stream))
        no_noise = std is not None and bool((std == 0).all())
        if has_correction and no_noise:
            zero_std.append(index)
        for boundary in boundaries:
            got = step["boundaries"][boundary][stream]
            values = {m: got[m] for m in ("max_abs", "rel_l2") if m in got}
            if boundary == tiers.PREV_SAMPLE_MEAN and std is not None and not no_noise and values:
                key = schema.tensor_key(index, boundary, stream)
                try:
                    values[tiers.MEAN_OVER_STD] = _mean_over_std(ref_t[key], cand_t[key], std)
                except ValueError:
                    pass  # malformed std: unmeasured here, so a bound on it fails below
            for metric, value in values.items():
                best = measured.setdefault(boundary, {}).get(metric)
                if best is None or value > best["max"] or math.isnan(value):
                    measured[boundary][metric] = {"max": value, "step": index}
            if got.get("nonfinite_reference") or got.get("nonfinite_candidate"):
                for tier in tiers.TIERS:
                    fail(tier, index, boundary, why="not finite")
            if boundary == tiers.NOISE_STD_DEV and std is not None and bool((std < 0).any()):
                fail("bounded", index, boundary, why="negative")
            if got["bitwise_equal"]:
                continue
            fail("bitwise", index, boundary, **values)
            if boundary == tiers.NOISE_STD_DEV:
                for tier in ("bounded", "corrected"):
                    fail(tier, index, boundary, why="noise std must be byte-equal")
            elif bounds and (broken := _bound_violation(bounds[boundary], got, values, no_noise)):
                fail("bounded", index, boundary, **broken)
        if has_correction and (
            problem := _correction_problem(reference, index, stream, ref_t, cand_t)
        ):
            fail("corrected", index, problem[0], why=problem[1])
    if not bounds:
        fail("bounded", 0, boundaries[0], why="no bound declared")
    if not has_correction:
        fail("corrected", 0, tiers.PREV_SAMPLE_MEAN, why="not exported")
    elif len(zero_std) == len(steps):
        fail("corrected", 0, tiers.NOISE_STD_DEV, why="no stochastic step")
    if mode != "forced" and "bitwise" in failures:
        fail("corrected", 0, boundaries[0], why=f"needs a forced replay, got {mode}")
    return failures, measured, zero_std


def verify_tier(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    reference_tensors: Mapping[str, Any] | None = None,
    candidate_tensors: Mapping[str, Any] | None = None,
    expected_claim_sha256: str | None = None,
) -> dict[str, Any]:
    """Check the tier claimed by ``reference`` (the rollout) against ``candidate`` (the replay).

    ``verdict`` is ``pass`` or ``fail`` for the claimed tier, or ``unclaimed`` when neither
    artifact claims one. ``reached`` is the highest tier the pair meets, whatever was
    claimed (``bounded`` can only be reached where a bound was declared). A claim above it
    fails, with ``first_violation`` naming the first boundary that breaks the claim and
    ``first_divergence`` the first one that is not byte-equal, or not finite: that reaches no tier.

    The claim is read from the rollout artifact, sealed before any replay exists. A replay
    that also claims must claim the same; a claim only the replay makes is accepted only with
    ``expected_claim_sha256``, the ``tiers.claim_sha256`` published before the run, which
    is checked whenever it is given.

    The claim applies only where both runs state conditions it declares (architecture,
    precision, batch composition, parallel layout); outside them no tier is certified.

    ``corrected`` certifies that the correction is *possible*, not that the error is small:
    the sizes are in ``measured``, and ``noise_std_zero_steps`` lists the steps that have no
    transition density, hence nothing to correct. It needs a replay from the rollout's own
    states (``forced``), because a mean conditioned on another state is not comparable.
    """

    report: dict[str, Any] = {
        "schema_version": TIER_REPORT_SCHEMA,
        "reference": reference.get("label"),
        "candidate": candidate.get("label"),
        "reference_sha256": reference.get("artifact_sha256"),
        "candidate_sha256": candidate.get("artifact_sha256"),
        "mode": None,
        "claimed": None,
        "claim_sha256": None,
        "reached": None,
        "verdict": "fail",
        "reasons": [],
        "first_divergence": None,
        "first_violation": None,
        "streams": {},
        "not_run": [],
    }
    reasons = report["reasons"]
    base = compare(
        reference,
        candidate,
        reference_tensors=reference_tensors,
        candidate_tensors=candidate_tensors,
    )
    if not base["steps"]:  # invalid artifact or different inputs: nothing was compared
        reasons.extend(base["reasons"])
        return report
    mode = report["mode"] = candidate["metadata"].get("mode", "capture")
    report["not_run"].extend(base["not_run"])
    claim = tiers.claim_of(reference) or tiers.claim_of(candidate)
    if claim is not None:
        report["claimed"], report["claim_sha256"] = claim["tier"], tiers.claim_sha256(claim)
    ref_t, cand_t = reference_tensors or {}, candidate_tensors or {}
    sides = {"reference": (reference, ref_t), "candidate": (candidate, cand_t)}
    reasons.extend(_refusals(claim, sides, expected_claim_sha256))
    if reasons:
        return report

    order = {b: i for i, b in enumerate(reference["boundaries"])}

    def first(found: list[dict[str, Any]]) -> dict[str, Any] | None:
        def rank(f: dict[str, Any]) -> tuple[int, int, int]:
            position = order.get(f["boundary"], -1)
            return f["step"], position, reference["streams"].index(f["stream"])

        return min(found, key=rank, default=None)

    failures: dict[str, dict[str, dict[str, Any]]] = {}
    for stream in reference["streams"]:
        entry = {} if claim is None else claim["streams"][stream]
        failures[stream], measured, zero_std = _judge_stream(
            stream, reference, base["steps"], entry.get("bounds", {}), mode, ref_t, cand_t
        )
        report["streams"][stream] = {
            "claimed": entry.get("tier"),
            "reached": next((t for t in tiers.TIERS if t not in failures[stream]), None),
            "measured": measured,
            "noise_std_zero_steps": zero_std,
        }
    report["reached"] = tiers.weakest([e["reached"] for e in report["streams"].values()])
    report["first_divergence"] = first([f["bitwise"] for f in failures.values() if "bitwise" in f])
    if claim is None:
        report["verdict"] = "unclaimed"
        return report
    broken = {
        stream: failures[stream][got["claimed"]]
        for stream, got in report["streams"].items()
        if got["claimed"] in failures[stream]
    }
    report["first_violation"] = first(list(broken.values()))
    for stream, at in broken.items():
        got = report["streams"][stream]
        reasons.append(
            f"{stream} claims {got['claimed']} but reaches {got['reached'] or 'no tier'}: "
            f"step {at['step']} {at['boundary']}.{stream}"
            + (f" ({at['why']})" if "why" in at else "")
        )
    if not reasons:
        report["verdict"] = "pass"
    return report


__all__ = ["TIER_REPORT_SCHEMA", "verify_tier"]
