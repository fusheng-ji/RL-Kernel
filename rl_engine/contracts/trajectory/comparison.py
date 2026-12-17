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
grids, initial state, every random draw and the solver state of step 0. The numerical
profile must name the same WS1 tolerance-contract fingerprint. In a strict profile every
step's dispatch witness must equal the declared dispatch (no silent fallback).

The report is plain JSON (``rlkernel.trajectory_conformance.v1``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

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
    return problems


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


__all__ = ["REL_L2_EPS", "REPORT_SCHEMA", "compare", "input_mismatches", "resolve_strict_tolerance"]
