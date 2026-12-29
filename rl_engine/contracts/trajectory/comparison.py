# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare two sealed denoising trajectories and locate the first divergence.

Every boundary of every step must be byte-equal (canonical digest). This is the WS1 invariance
contract (``forward_invariance``: bitwise, atol = rtol = 0); a run that is allowed to differ
claims a tier (:mod:`~rl_engine.contracts.trajectory.tier_check`). Kept tensors, when both sides
have them, add the size of a difference to the report and show that the values are finite: two
equal NaNs do not pass.

Inputs must match before outputs are compared: model / adapter identity, solver and sigma
grids, initial state, every random draw, the solver state of step 0 and, where recorded, the
condition inputs of every sample. The numerical profile must name the same WS1
tolerance-contract fingerprint. In a strict profile every step's dispatch witness must equal
the dispatch its side declared, in both runs (no silent fallback).

The report is plain JSON (``rlkernel.trajectory_conformance.v1``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.contracts.trajectory import schema

REPORT_SCHEMA = "rlkernel.trajectory_conformance.v1"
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


def tensor_metrics(ref: Any, cand: Any) -> dict[str, Any]:
    """Size of the difference. An element that is not finite counts as infinitely far, unless both
    sides hold the same infinity or both hold a NaN."""

    import torch

    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return {"layout_differs": True}
    r, c = ref.double(), cand.double()
    r_fin, c_fin = torch.isfinite(r), torch.isfinite(c)
    same = (r == c) | (r.isnan() & c.isnan())
    diff = torch.where(same, 0.0, torch.where(r_fin & c_fin, (c - r).abs(), torch.inf))
    norm = float(torch.where(r_fin, r, 0.0).norm())
    return {
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "rel_l2": float(diff.norm()) / max(norm, REL_L2_EPS),
        "mismatch_count": int((diff != 0).sum()),
        "numel": int(r.numel()),
        "nonfinite_reference": int((~r_fin).sum()),
        "nonfinite_candidate": int((~c_fin).sum()),
        "nonfinite_mask_equal": bool(torch.equal(r_fin, c_fin)),
    }


def undeclared_dispatch(
    artifact: Mapping[str, Any], *, strict: bool = True
) -> list[Mapping[str, Any]]:
    """The step records that ran something else than their profile declares, if its ``strict`` is
    the given one."""

    declared = artifact["profile"].get("dispatch")
    if declared is None or bool(artifact["profile"].get("strict", True)) != strict:
        return []
    return [r for r in artifact["step_records"] if r["dispatch"] != declared]


def compare(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    reference_tensors: Mapping[str, Any] | None = None,
    candidate_tensors: Mapping[str, Any] | None = None,
    mode: str = "capture",
) -> dict[str, Any]:
    """Conformance report of ``candidate`` against ``reference``.

    ``mode`` labels how the candidate was produced (``capture``, ``forced``, ``free_running``).
    The verdict is ``pass`` only when the inputs match, both sides ran what they declared, every
    boundary is byte-equal and no kept value is NaN or infinite.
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
    reasons, not_run = report["reasons"], report["not_run"]
    for name, artifact in (("reference", reference), ("candidate", candidate)):
        try:
            schema.verify(artifact)
        except (KeyError, TypeError, ValueError) as exc:
            reasons.append(f"{name} artifact invalid: {exc}")
    if reasons:
        return report

    report["profile"] = dict(candidate["profile"])
    report["model"] = dict(candidate["model"])
    conditions = _conditions(reference, candidate)
    if conditions["status"] == "not_recorded":
        not_run.append("condition inputs: not recorded by either side")
    else:
        report["condition_inputs"] = conditions
        fields = sorted({n["field"] for n in conditions["not_compared"]})
        if fields:
            not_run.append(f"condition input content (recorded only): {fields}")
    problems = input_mismatches(reference, candidate)
    if problems:
        reasons.extend(f"input mismatch: {p}" for p in problems)
        return report

    report["class"] = "strict"
    have_tensors = reference_tensors is not None and candidate_tensors is not None
    ref_t: Mapping[str, Any] = reference_tensors or {}
    cand_t: Mapping[str, Any] = candidate_tensors or {}
    if not have_tensors:
        not_run.append("tensor metrics: no tensors kept (digest comparison only)")
    if reference["rng"]["kind"] == "not_recorded":
        not_run.append("per-step random draws: not recorded by the source recorder")

    # (step, position in the step, entry): the smallest one is the first divergence
    divergences: list[tuple[int, int, dict[str, Any]]] = []
    for side, artifact in (("reference", reference), ("candidate", candidate)):
        if artifact["profile"].get("dispatch") is None:
            not_run.append(f"dispatch witness: the {side} profile declares no dispatch")
        if ran := undeclared_dispatch(artifact, strict=False):
            steps = [r["index"] for r in ran]
            not_run.append(
                f"dispatch witness: the {side} did not run its declared dispatch at steps {steps}, "
                "and its profile is not strict"
            )
        for record in undeclared_dispatch(artifact):
            index, declared = record["index"], artifact["profile"]["dispatch"]
            what = "dispatch" if side == "candidate" else "reference dispatch"
            reasons.append(
                f"step {index}: {what} {record['dispatch']} differs from declared {declared}"
            )
            entry = {"step": index, "boundary": "dispatch"}
            if side == "reference":
                entry["side"] = side
            divergences.append((index, -1, entry))

    streams, boundaries = reference["streams"], reference["boundaries"]
    largest, total = {s: 0.0 for s in streams}, {s: 0.0 for s in streams}
    order = [(b, s) for b in boundaries for s in streams]
    differing = unmeasured = 0
    not_finite: list[str] = []
    for ref_rec, cand_rec in zip(reference["step_records"], candidate["step_records"]):
        index = ref_rec["index"]
        step: dict[str, dict[str, Any]] = {b: {} for b in boundaries}
        for position, (boundary, stream) in enumerate(order):
            equal = ref_rec["digests"][boundary][stream] == cand_rec["digests"][boundary][stream]
            entry = {"bitwise_equal": equal}
            key = schema.tensor_key(index, boundary, stream)
            if key in ref_t and key in cand_t:
                entry.update(tensor_metrics(ref_t[key], cand_t[key]))
                if boundary == reference["state_boundary"] and "rel_l2" in entry:
                    largest[stream] = max(largest[stream], entry["rel_l2"])
                    total[stream] += entry["rel_l2"]
            finite = not (entry.get("nonfinite_reference") or entry.get("nonfinite_candidate"))
            unmeasured += "nonfinite_reference" not in entry
            if equal and not finite:
                not_finite.append(f"step {index} {boundary}.{stream}")
            step[boundary][stream] = {**entry, "pass": equal and finite}
            if not equal:
                differing += 1
                where = {"step": index, "boundary": boundary, "stream": stream}
                divergences.append((index, position, {**where, **entry}))
        report["steps"].append({"step": index, "boundaries": step})

    report["summary"] = {
        "compared": len(order) * len(report["steps"]),
        "bitwise_differing": differing,
        "bitwise_equal": differing == 0,
        "final_state_bitwise_equal": (
            reference["final_state_sha256"] == candidate["final_state_sha256"]
        ),
    }
    if unmeasured:
        total_entries = report["summary"]["compared"]
        not_run.append(f"finite values: not checked for {unmeasured} of {total_entries} digests")
    if not_finite:
        more = f" and {len(not_finite) - 1} more" if len(not_finite) > 1 else ""
        reasons.append(f"values that are not finite, equal on both sides: {not_finite[0]}{more}")
    if have_tensors:
        report["summary"]["state_rel_l2_max"] = largest
        report["summary"]["state_rel_l2_integrated"] = total
    if divergences:
        first = min(divergences, key=lambda d: d[:2])[2]
        report["first_divergence"] = first
        if not reasons:
            reasons.append(
                f"first divergence at step {first['step']} {first['boundary']}.{first['stream']}"
            )
    if not reasons:
        report["verdict"] = "pass"
    return report


__all__ = [
    "REL_L2_EPS",
    "REPORT_SCHEMA",
    "compare",
    "input_mismatches",
    "tensor_metrics",
    "undeclared_dispatch",
]
