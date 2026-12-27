# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare two sealed denoising trajectories and locate the first divergence.

Two verdict classes, never mixed:

* **strict** (default): every boundary of every step is byte-equal (canonical digest).
  This is the WS1 invariance contract (``forward_invariance``: bitwise, atol = rtol = 0).
* **bounded**: every boundary satisfies ``|c - r| <= atol + rtol * |r|`` with matching
  non-finite masks, under a :class:`~rl_engine.contracts.numerical.ToleranceSpec`
  resolved from the WS1 registry by the caller. No thresholds live in this module; a
  bounded comparison needs both sides' tensors and fails closed without them.

Inputs must match before outputs are compared: model / adapter identity, solver and sigma
grids, initial state, every random draw, the solver state of step 0 and, where recorded, the
condition inputs of every sample. The numerical profile must name the same WS1
tolerance-contract fingerprint. In a strict profile every step's dispatch witness must equal
the declared dispatch (no silent fallback).

The report is plain JSON (``rlkernel.trajectory_conformance.v1``).

:func:`verify_tier` checks the consistency tier the rollout artifact claims
(:mod:`rl_engine.contracts.trajectory.tiers`) and reports the highest tier reached
(``rlkernel.trajectory_tier.v1``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema, tiers

REPORT_SCHEMA = "rlkernel.trajectory_conformance.v1"
TIER_REPORT_SCHEMA = "rlkernel.trajectory_tier.v1"
# Versioned epsilon for relative L2: ||c - r|| / max(||r||, REL_L2_EPS).
REL_L2_EPS = 1e-12
INPUT_KEYS = ("digest_convention", "streams", "boundaries", "state_boundary", "num_steps")


def input_mismatches(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> list[str]:
    """What the two runs were *given* differently; a drift comparison needs none."""

    problems: list[str] = []
    for key in INPUT_KEYS:
        if reference[key] != candidate[key]:
            problems.append(f"{key} differs")
    if problems:
        return problems
    if reference["model"] != candidate["model"]:
        keys = sorted(
            k
            for k in set(reference["model"]) | set(candidate["model"])
            if reference["model"].get(k) != candidate["model"].get(k)
        )
        problems.append(f"model identity differs: {keys}")
    if reference["solver"] != candidate["solver"]:
        problems.append("solver differs")
    if reference["sigma_grids"] != candidate["sigma_grids"]:
        problems.append("sigma grids differ")
    if reference["rng"] != candidate["rng"]:
        problems.append("rng kind differs")
    if reference["initial_state"] != candidate["initial_state"]:
        problems.append("initial state differs")
    ref_fp = reference["profile"].get("tolerance_contract_fingerprint")
    cand_fp = candidate["profile"].get("tolerance_contract_fingerprint")
    if ref_fp != cand_fp:
        problems.append("tolerance contract fingerprint differs")
    for a, b in zip(reference["step_records"], candidate["step_records"]):
        if a["draws"] != b["draws"]:
            problems.append(f"random draws differ at step {a['index']}")
            break
    first_ref, first_cand = reference["step_records"][0], candidate["step_records"][0]
    if first_ref["solver_state"] != first_cand["solver_state"]:
        problems.append("initial solver state differs")
    conditions = _conditions(reference, candidate)
    problems.extend(f"condition inputs: {cond.describe(m)}" for m in conditions["mismatches"])
    return problems


def _conditions(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    return cond.compare_conditions(
        reference.get(cond.ARTIFACT_KEY), candidate.get(cond.ARTIFACT_KEY)
    )


def _tensor_metrics(ref: Any, cand: Any, atol: float, rtol: float) -> dict[str, Any]:
    import torch

    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return {"layout_differs": True, "within_bound": False}
    r, c = ref.double(), cand.double()
    r_fin, c_fin = torch.isfinite(r), torch.isfinite(c)
    nonfinite_ref = int((~r_fin).sum())
    nonfinite_cand = int((~c_fin).sum())
    mask_equal = bool(torch.equal(r_fin, c_fin))
    both = r_fin & c_fin
    diff = torch.where(both, (c - r).abs(), torch.zeros_like(r))
    ref_f = torch.where(both, r, torch.zeros_like(r))
    max_abs = float(diff.max()) if diff.numel() else 0.0
    rel_l2 = float(diff.norm()) / max(float(ref_f.norm()), REL_L2_EPS) if diff.numel() else 0.0
    within = mask_equal and bool((diff <= atol + rtol * ref_f.abs()).all())
    return {
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "mismatch_count": int((diff != 0).sum()),
        "numel": int(r.numel()),
        "nonfinite_reference": nonfinite_ref,
        "nonfinite_candidate": nonfinite_cand,
        "nonfinite_mask_equal": mask_equal,
        "within_bound": within,
    }


def compare(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    tolerance: Any | None = None,
    reference_tensors: Mapping[str, Any] | None = None,
    candidate_tensors: Mapping[str, Any] | None = None,
    mode: str = "capture",
) -> dict[str, Any]:
    """Conformance report of ``candidate`` against ``reference``.

    ``tolerance`` is a WS1 ``ToleranceSpec`` (``mode == "bitwise"`` means strict) or
    ``None`` for strict. ``mode`` labels how the candidate was produced (``capture``,
    ``forced``, ``free_running``). The verdict is ``pass`` only when the inputs match,
    the dispatch is as declared and every compared boundary passes.
    """

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "mode": mode,
        "reference": reference.get("label"),
        "candidate": candidate.get("label"),
        "verdict": "fail",
        "reasons": [],
        "first_divergence": None,
        "steps": [],
        "not_run": [],
    }
    for name, artifact in (("reference", reference), ("candidate", candidate)):
        try:
            schema.verify(artifact)
        except (KeyError, TypeError, ValueError) as exc:
            report["reasons"].append(f"{name} artifact invalid: {exc}")
    if report["reasons"]:
        return report

    report["profile"] = dict(candidate["profile"])
    report["model"] = dict(candidate["model"])
    conditions = _conditions(reference, candidate)
    if conditions["status"] == "not_recorded":
        report["not_run"].append("condition inputs: not recorded by either side")
    else:
        report["condition_inputs"] = conditions
        fields = sorted({n["field"] for n in conditions["not_compared"]})
        if fields:
            report["not_run"].append(f"condition input content (recorded only): {fields}")
    problems = input_mismatches(reference, candidate)
    if problems:
        report["reasons"].extend(f"input mismatch: {p}" for p in problems)
        return report

    strict = tolerance is None or getattr(tolerance, "mode", "bitwise") == "bitwise"
    if strict and tolerance is not None and (tolerance.atol != 0.0 or tolerance.rtol != 0.0):
        report["reasons"].append("bitwise tolerance must have atol = rtol = 0")
        return report
    atol = rtol = 0.0
    if not strict and tolerance is not None:
        atol, rtol = float(tolerance.atol), float(tolerance.rtol)
    report["class"] = "strict" if strict else "bounded"
    report["tolerance"] = None if tolerance is None else tolerance.to_dict()
    declared = candidate["profile"].get("dispatch")
    have_tensors = reference_tensors is not None and candidate_tensors is not None
    ref_t: Mapping[str, Any] = reference_tensors or {}
    cand_t: Mapping[str, Any] = candidate_tensors or {}
    if not strict and not have_tensors:
        report["reasons"].append("bounded comparison needs both sides' tensors")
        return report
    if not have_tensors:
        report["not_run"].append("tensor metrics: no tensors kept (digest comparison only)")
    if reference["rng"]["kind"] == "not_recorded":
        report["not_run"].append("per-step random draws: not recorded by the source recorder")
    if declared is None:
        report["not_run"].append("dispatch witness: profile declares no dispatch")

    profile_strict = bool(candidate["profile"].get("strict", True))
    streams, boundaries = reference["streams"], reference["boundaries"]
    per_stream_max: dict[str, float] = {s: 0.0 for s in streams}
    per_stream_sum: dict[str, float] = {s: 0.0 for s in streams}
    compared = differing = 0

    for ref_rec, cand_rec in zip(reference["step_records"], candidate["step_records"]):
        index = ref_rec["index"]
        step_entry: dict[str, Any] = {"step": index, "boundaries": {}}
        if profile_strict and declared is not None and cand_rec["dispatch"] != declared:
            report["reasons"].append(
                f"step {index}: dispatch {cand_rec['dispatch']} differs from declared {declared}"
            )
            if report["first_divergence"] is None:
                report["first_divergence"] = {"step": index, "boundary": "dispatch"}
        for boundary in boundaries:
            for stream in streams:
                ref_digest = ref_rec["digests"].get(boundary, {}).get(stream)
                cand_digest = cand_rec["digests"].get(boundary, {}).get(stream)
                if ref_digest is None and cand_digest is None:
                    continue  # sparse source record (converted ledger): nothing to compare
                compared += 1
                equal = ref_digest is not None and ref_digest == cand_digest
                entry: dict[str, Any] = {"bitwise_equal": equal}
                if ref_digest is None or cand_digest is None:
                    entry["missing_in"] = "reference" if ref_digest is None else "candidate"
                key = schema.tensor_key(index, boundary, stream)
                if have_tensors and key in ref_t and key in cand_t:
                    entry.update(_tensor_metrics(ref_t[key], cand_t[key], atol, rtol))
                    if boundary == reference["state_boundary"] and "rel_l2" in entry:
                        per_stream_max[stream] = max(per_stream_max[stream], entry["rel_l2"])
                        per_stream_sum[stream] += entry["rel_l2"]
                elif not strict or "missing_in" in entry:
                    entry["within_bound"] = False
                    entry["missing_tensor"] = True
                passed = equal if strict else bool(entry.get("within_bound", False))
                entry["pass"] = passed
                if not equal:
                    differing += 1
                if not passed and report["first_divergence"] is None:
                    report["first_divergence"] = {
                        "step": index,
                        "boundary": boundary,
                        "stream": stream,
                        **{k: v for k, v in entry.items() if k != "pass"},
                    }
                step_entry["boundaries"].setdefault(boundary, {})[stream] = entry
        report["steps"].append(step_entry)

    final_equal = reference["final_state_sha256"] == candidate["final_state_sha256"]
    report["summary"] = {
        "compared": compared,
        "bitwise_differing": differing,
        "bitwise_equal": differing == 0,
        "final_state_bitwise_equal": final_equal,
    }
    if have_tensors:
        report["summary"]["state_rel_l2_max"] = per_stream_max
        report["summary"]["state_rel_l2_integrated"] = per_stream_sum
        for stream, value in per_stream_max.items():
            if math.isnan(value):
                report["reasons"].append(f"{stream}: non-finite relative L2")
    if report["first_divergence"] is not None and not any(
        r.startswith("step ") for r in report["reasons"]
    ):
        d = report["first_divergence"]
        report["reasons"].append(
            f"first divergence at step {d['step']} {d['boundary']}.{d.get('stream', '')}"
        )
    if not report["reasons"]:
        report["verdict"] = "pass"
    return report


def _foreign_tensors(artifact: Mapping[str, Any], tensors: Mapping[str, Any]) -> list[str]:
    """Keys of kept step tensors whose bytes are not the ones the artifact sealed."""

    canonical = artifact["digest_convention"] == dg.CANONICAL
    digest = dg.tensor_digest if canonical else dg.ledger_wrapped_digest
    bad = []
    for record in artifact["step_records"]:
        index = record["index"]
        sealed = {
            schema.tensor_key(index, b, s): d
            for b, per_stream in record["digests"].items()
            for s, d in per_stream.items()
        }
        sealed.update({schema.draw_key(index, s): d["sha256"] for s, d in record["draws"].items()})
        bad += [k for k, d in sealed.items() if k in tensors and digest(tensors[k]) != d]
    return bad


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
    if draw is not None:
        # The fields must explain the sampled state: prev_sample = mean + std * noise, up to
        # the rounding of one product, one sum and one cast in the coarsest dtype involved.
        eps = max(torch.finfo(t.dtype).eps for t in (mean, std, state, draw))
        noise = scale * draw.double()
        slack = 2 * eps * (mean.double().abs() + noise.abs())
        if bool(((state.double() - mean.double() - noise).abs() > slack).any()):
            return tiers.PREV_SAMPLE_MEAN, "mean + std * noise is not the sampled state"
    return None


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
    ``first_divergence`` the first one that is not byte-equal.

    The claim is read from the rollout artifact, sealed before any replay exists. A replay
    that also claims must claim the same; a claim only the replay makes is accepted only with
    ``expected_claim_sha256``, the :func:`tiers.claim_sha256` published before the run, which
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
    ref_t: Mapping[str, Any] = reference_tensors or {}
    cand_t: Mapping[str, Any] = candidate_tensors or {}
    base = compare(
        reference,
        candidate,
        reference_tensors=reference_tensors,
        candidate_tensors=candidate_tensors,
    )
    if not base["steps"]:  # invalid artifact or different inputs: nothing was compared
        reasons.extend(base["reasons"])
        return report
    mode = candidate["metadata"].get("mode", "capture")
    report["mode"] = mode
    report["not_run"].extend(base["not_run"])

    ref_claim, cand_claim = tiers.claim_of(reference), tiers.claim_of(candidate)
    claim = ref_claim if ref_claim is not None else cand_claim
    if claim is not None:
        report["claimed"], report["claim_sha256"] = claim["tier"], tiers.claim_sha256(claim)
        if cand_claim is not None and cand_claim != claim:
            reasons.append("rollout and replay claim different tiers or bounds")
        if ref_claim is None and expected_claim_sha256 is None:
            reasons.append("only the replay claims a tier, and no claim digest was published")
    if expected_claim_sha256 is not None and report["claim_sha256"] != expected_claim_sha256:
        reasons.append("the claim is not the one published before the run")
    for side, artifact, tensors in (
        ("reference", reference, ref_t),
        ("candidate", candidate, cand_t),
    ):
        if claim is not None:
            for why in tiers.outside_conditions(claim, artifact["profile"]):
                reasons.append(f"{side} ran outside the declared conditions: {why}")
        foreign = _foreign_tensors(artifact, tensors)
        if foreign:
            reasons.append(f"{side} tensors are not the sealed ones: {foreign[:3]}")
        declared = artifact["profile"].get("dispatch")
        if declared is not None and artifact["profile"].get("strict", True):
            steps = [r["index"] for r in artifact["step_records"] if r["dispatch"] != declared]
            if steps:
                reasons.append(f"{side} did not run the declared dispatch at steps {steps}")
    if reasons:  # not the claimed artifacts, conditions, execution or data: certify nothing
        return report

    boundaries, streams = reference["boundaries"], reference["streams"]
    has_correction = {tiers.PREV_SAMPLE_MEAN, tiers.NOISE_STD_DEV} <= set(boundaries)
    # tier -> stream -> first failure, in (step, boundary, stream) order
    failures: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in tiers.TIERS}

    def fail(tier: str, step: int, boundary: str, stream: str, **why: Any) -> None:
        failures[tier].setdefault(
            stream, {"step": step, "boundary": boundary, "stream": stream, **why}
        )

    for stream in streams:
        entry = None if claim is None else claim["streams"][stream]
        bounds = {} if entry is None else entry.get("bounds", {})
        measured: dict[str, dict[str, dict[str, Any]]] = {}
        zero_std: list[int] = []
        for step in base["steps"]:
            index = step["step"]
            std = ref_t.get(schema.tensor_key(index, tiers.NOISE_STD_DEV, stream))
            stochastic = std is not None and bool((std > 0).any())
            if has_correction and std is not None and not stochastic:
                zero_std.append(index)
            for boundary in boundaries:
                got = step["boundaries"].get(boundary, {}).get(stream)
                if got is None:
                    continue  # sparse source record
                values = {m: got[m] for m in ("max_abs", "rel_l2") if m in got}
                if boundary == tiers.PREV_SAMPLE_MEAN and stochastic and "max_abs" in got:
                    key = schema.tensor_key(index, boundary, stream)
                    try:
                        values[tiers.MEAN_OVER_STD] = _mean_over_std(ref_t[key], cand_t[key], std)
                    except ValueError:
                        pass  # malformed std: unmeasured here, so a bound on it fails below
                for metric, value in values.items():
                    best = measured.setdefault(boundary, {}).get(metric)
                    if best is None or value > best["max"] or math.isnan(value):
                        measured[boundary][metric] = {"max": value, "step": index}
                if got["bitwise_equal"]:
                    continue
                fail("bitwise", index, boundary, stream, **values)
                if boundary == tiers.NOISE_STD_DEV:
                    for tier in ("bounded", "corrected"):
                        fail(tier, index, boundary, stream, why="noise std must be byte-equal")
                    continue
                if not bounds:
                    continue
                if not values or got["nonfinite_reference"] or got["nonfinite_candidate"]:
                    fail("bounded", index, boundary, stream, why="not measurable or not finite")
                    continue
                for metric, limit in bounds[boundary].items():
                    if metric == tiers.MEAN_OVER_STD and std is not None and not stochastic:
                        continue  # undefined at zero std; the state's own bound covers the step
                    value = values.get(metric)
                    if value is None or not value <= limit:
                        fail(
                            "bounded",
                            index,
                            boundary,
                            stream,
                            metric=metric,
                            value=value,
                            bound=limit,
                        )
            if has_correction:
                problem = _correction_problem(reference, index, stream, ref_t, cand_t)
                if problem is not None:
                    fail("corrected", index, problem[0], stream, why=problem[1])
        if not bounds:
            fail("bounded", 0, boundaries[0], stream, why="no bound declared")
        if not has_correction:
            fail("corrected", 0, tiers.PREV_SAMPLE_MEAN, stream, why="not exported")
        elif len(zero_std) == len(base["steps"]):
            fail("corrected", 0, tiers.NOISE_STD_DEV, stream, why="no stochastic step")
        if mode != "forced" and stream in failures["bitwise"]:
            fail("corrected", 0, boundaries[0], stream, why=f"needs a forced replay, got {mode}")
        report["streams"][stream] = {
            "claimed": None if entry is None else entry["tier"],
            "reached": next((t for t in tiers.TIERS if stream not in failures[t]), None),
            "measured": measured,
            "noise_std_zero_steps": zero_std,
        }

    def first(found: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not found:
            return None
        order = {b: i for i, b in enumerate(boundaries)}
        return min(
            found,
            key=lambda f: (f["step"], order.get(f["boundary"], -1), streams.index(f["stream"])),
        )

    report["reached"] = tiers.weakest([e["reached"] for e in report["streams"].values()])
    report["first_divergence"] = first(list(failures["bitwise"].values()))
    if claim is None:
        report["verdict"] = "unclaimed"
        return report
    broken = {}
    for stream in streams:
        tier = claim["streams"][stream]["tier"]
        if stream in failures[tier]:
            broken[stream] = failures[tier][stream]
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


def resolve_strict_tolerance(op_class: str, dtype: Any, backend_profile: str | None = None) -> Any:
    """The WS1 bitwise cell (``forward_invariance``) for one op class and dtype."""

    from rl_engine.contracts import numerical

    return numerical.resolve_tolerance(
        numerical.load_contract(),
        judgment="forward_invariance",
        op_class=op_class,
        dtype=dtype,
        backend_profile=backend_profile,
    )


__all__ = [
    "REL_L2_EPS",
    "REPORT_SCHEMA",
    "TIER_REPORT_SCHEMA",
    "compare",
    "input_mismatches",
    "resolve_strict_tolerance",
    "verify_tier",
]
