# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the gradients of a parallel run with those of one process."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Mapping, Optional

import torch

from rl_engine.validation.parallel_gradients.capture import GradientSnapshot
from rl_engine.validation.parallel_gradients.schema import (
    DEFAULT_TOLERANCE,
    GradientAlert,
    GradientAlertKind,
    GradientCheckConfig,
    GradientReport,
    ParameterStats,
)

_POWERS = ((1.0, "{}"), (0.5, "sqrt({})"), (2.0, "{}^2"))
_MEANING = {
    GradientAlertKind.WRONG_FACTOR: (
        "the direction is right and the size is not: look for a gather or a loss that is summed "
        "over ranks which already hold the whole gradient, or averaged where each holds a part"
    ),
    GradientAlertKind.WRONG_DIRECTION: (
        "no factor repairs it: contributions of other ranks are lost, or added to the wrong shard"
    ),
    GradientAlertKind.ROUNDING: (
        "the same layout is right in a higher precision: look for a long sum in low precision"
    ),
    GradientAlertKind.MISSING: "the parallel run has no gradient here",
    GradientAlertKind.UNEXPECTED: "only the parallel run has a gradient here",
    GradientAlertKind.RANKS_DIFFER: (
        "the ranks hold different gradients for the same parameter, so its copies drift apart"
    ),
}


def name_factor(value: float, axes: Mapping[str, int], tolerance: float = 0.02) -> Optional[str]:
    """Name ``value`` by the parallel axes: "x4 = sp", "/2 = sqrt(sp)", "x3"; None if it is no
    axis size, root, square or whole number. Several axes that fit are all named."""

    if value <= 0 or not math.isfinite(value):
        return None
    size, sign = (value, "x") if value >= 1 else (1 / value, "/")
    fits = [
        (n**power, form.format(axis))
        for power, form in _POWERS
        for axis, n in axes.items()
        if n > 1 and abs(size / n**power - 1) <= tolerance
    ]
    if fits:
        return f"{sign}{fits[0][0]:.3g} = " + " or ".join(name for _, name in fits)
    whole = round(size)
    return f"{sign}{whole}" if whole > 1 and abs(size / whole - 1) <= tolerance else None


def compare_gradients(
    reference: GradientSnapshot,
    candidate: GradientSnapshot,
    *,
    axes: Mapping[str, int],
    precision: Optional[torch.dtype] = None,
    reported_norm: Optional[float] = None,
    higher_precision: Optional[GradientSnapshot] = None,
    config: Optional[GradientCheckConfig] = None,
) -> GradientReport:
    """Judge every parameter of ``candidate``, the parallel run, against ``reference``, one process.

    axes: size of every parallel axis, e.g. ``{"dp": 2, "sp": 4}``; used to name factors.
    precision: the dtype the parallel run computed in, which sets the tolerance. Default: the
        lowest dtype among its gradients. Pass it when autocast or FSDP mixed precision returns
        FP32 gradients of a BF16 backward.
    reported_norm: the total norm the training loop reports for the same gradients, before clipping.
    higher_precision: the same parallel layout run in a higher precision. A parameter that is right
        there and wrong in ``candidate`` is reported as rounding.
    """

    cfg = config or GradientCheckConfig()
    if precision is None:
        precision = max(
            {g.dtype for g in candidate.gradients.values()} or {torch.float32},
            key=lambda dtype: torch.finfo(dtype).eps,
        )
    if cfg.tolerance is None and precision not in DEFAULT_TOLERANCE:
        raise ValueError(f"no default tolerance for {precision}; set GradientCheckConfig.tolerance")
    tolerance = DEFAULT_TOLERANCE[precision] if cfg.tolerance is None else cfg.tolerance
    total = _total_norm(reference)
    floor = total * tolerance * cfg.negligible_share
    names = list(reference.gradients) + [
        n for n in candidate.gradients if n not in reference.gradients
    ]
    stats = []
    for name in names:
        spread = candidate.rank_spread.get(name, 0.0)
        ours, theirs = candidate.gradients.get(name), reference.gradients.get(name)
        entry = _judge(name, theirs, ours, spread, tolerance, floor)
        if higher_precision is not None and entry.verdict in _REPAIRABLE:
            tighter = _judge(
                name, theirs, higher_precision.gradients.get(name), 0.0, tolerance, floor
            )
            if tighter.verdict == "ok":
                entry = replace(entry, verdict=GradientAlertKind.ROUNDING.value)
        stats.append(entry)

    candidate_norm = _total_norm(candidate)
    alerts = _group_alerts(stats, axes, max(cfg.factor_tolerance, tolerance))
    if reported_norm is not None:
        ratio = reported_norm / candidate_norm if candidate_norm else math.inf
        low = any(g.dtype == torch.bfloat16 for g in candidate.gradients.values())
        allowed = (1e-2 if low else 1e-3) if cfg.norm_tolerance is None else cfg.norm_tolerance
        if not abs(ratio - 1) <= allowed:
            factor = name_factor(ratio, axes, cfg.factor_tolerance)
            alerts.append(
                GradientAlert(
                    GradientAlertKind.WRONG_NORM,
                    (),
                    ratio,
                    factor,
                    f"the loop reports a gradient norm of {reported_norm:.6g}, the gradients have "
                    f"{candidate_norm:.6g} ({factor or f'x{ratio:.4g}'}); clipping uses the "
                    "reported one",
                )
            )
    return GradientReport(
        axes=dict(axes),
        tolerance=tolerance,
        parameters=tuple(stats),
        alerts=tuple(alerts),
        reference_norm=total,
        candidate_norm=candidate_norm,
        reported_norm=reported_norm,
        uniform_factor=_uniform_factor(stats, max(cfg.factor_tolerance, tolerance)),
    )


_REPAIRABLE = (GradientAlertKind.WRONG_FACTOR.value, GradientAlertKind.WRONG_DIRECTION.value)


def _total_norm(snapshot: GradientSnapshot) -> float:
    return math.sqrt(sum(g.double().square().sum().item() for g in snapshot.gradients.values()))


def _judge(
    name: str,
    reference: Optional[torch.Tensor],
    candidate: Optional[torch.Tensor],
    spread: float,
    tolerance: float,
    floor: float,
) -> ParameterStats:
    present = reference if reference is not None else candidate
    assert present is not None
    if reference is not None and candidate is not None and reference.shape != candidate.shape:
        raise ValueError(
            f"{name}: the reference has shape {tuple(reference.shape)}, the parallel run "
            f"{tuple(candidate.shape)}; pass whole parameters"
        )
    zero = torch.zeros(())
    r = (zero if reference is None else reference).double()
    c = (zero if candidate is None else candidate).double()
    r_norm, c_norm = r.norm().item(), c.norm().item()
    error = ratio = cosine = residual = None
    if r_norm > 0:
        error = (c - r).norm().item() / r_norm
        ratio = (c * r).sum().item() / r_norm**2
        if c_norm > 0:
            cosine = max(-1.0, min(1.0, ratio * r_norm / c_norm))
            residual = (c - ratio * r).norm().item() / c_norm

    if not math.isfinite(r_norm + c_norm):
        verdict = GradientAlertKind.WRONG_DIRECTION.value
    elif not math.isfinite(spread) or (spread > tolerance and max(r_norm, c_norm) > floor):
        verdict = GradientAlertKind.RANKS_DIFFER.value
    elif max(r_norm, c_norm) <= floor:
        verdict = "negligible"
    elif c_norm <= floor and (candidate is None or c_norm == 0):
        verdict = GradientAlertKind.MISSING.value
    elif r_norm <= floor and (reference is None or r_norm == 0):
        verdict = GradientAlertKind.UNEXPECTED.value
    elif error is not None and error <= tolerance:
        verdict = "ok"
    elif residual is not None and residual <= tolerance and ratio is not None and ratio > 0:
        verdict = GradientAlertKind.WRONG_FACTOR.value
    else:
        verdict = GradientAlertKind.WRONG_DIRECTION.value
    return ParameterStats(
        name=name,
        elements=present.numel(),
        reference_norm=r_norm,
        candidate_norm=c_norm,
        relative_error=error,
        ratio=ratio,
        cosine=cosine,
        residual=residual,
        rank_spread=spread,
        verdict=verdict,
    )


def _group_alerts(
    stats: list[ParameterStats], axes: Mapping[str, int], tolerance: float
) -> list[GradientAlert]:
    """One alert per fault and factor, so that one bug in a 40-layer model reads as one line."""

    groups: dict[tuple[str, Optional[str]], list[ParameterStats]] = {}
    for s in stats:
        if s.verdict in ("ok", "negligible"):
            continue
        factor = None
        if s.verdict == GradientAlertKind.WRONG_FACTOR.value and s.ratio is not None:
            factor = name_factor(s.ratio, axes, tolerance) or f"x{s.ratio:.2g}"
        groups.setdefault((s.verdict, factor), []).append(s)
    alerts = []
    for (verdict, factor), members in groups.items():
        kind = GradientAlertKind(verdict)
        if factor is not None:
            value = sum(m.ratio or 0.0 for m in members) / len(members)
        elif kind is GradientAlertKind.RANKS_DIFFER:
            value = max(m.rank_spread for m in members)
        else:
            value = max(m.relative_error or 0.0 for m in members)
        shown = ", ".join(m.name for m in members[:3])
        more = f" and {len(members) - 3} more" if len(members) > 3 else ""
        size = factor if factor is not None else f"off by up to {value:.2g} of its norm"
        alerts.append(
            GradientAlert(
                kind,
                tuple(m.name for m in members),
                value,
                factor,
                f"{kind.value}, {size}: {shown}{more}; {_MEANING[kind]}",
            )
        )
    return alerts


def _uniform_factor(stats: list[ParameterStats], tolerance: float) -> Optional[float]:
    judged = [s for s in stats if s.verdict != "negligible"]
    ratios = [
        s.ratio
        for s in judged
        if s.verdict == GradientAlertKind.WRONG_FACTOR.value and s.ratio is not None
    ]
    if not ratios or len(ratios) != len(judged):
        return None
    mean = sum(ratios) / len(ratios)
    return mean if max(abs(r / mean - 1) for r in ratios) <= tolerance else None
