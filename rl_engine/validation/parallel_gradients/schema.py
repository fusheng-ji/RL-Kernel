# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Config and report of the parallel gradient check. The report's field names are stable."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional

import torch

PARALLEL_GRADIENT_SCHEMA_VERSION = "parallel-gradient-check/v1"

# Largest healthy relative error of a gradient computed in this precision. Compare BF16 runs with an
# FP32 reference.
DEFAULT_TOLERANCE = {torch.float64: 1e-5, torch.float32: 1e-3, torch.bfloat16: 0.1}


@dataclass(frozen=True)
class GradientCheckConfig:
    """Tolerances.

    tolerance: largest relative error per parameter. None: by the precision of the parallel run.
    norm_tolerance: largest relative error of the gradient norm the training loop reports. None:
        1e-3, or 1e-2 for BF16 gradients, whose norm is returned in BF16.
    factor_tolerance: how close a factor must be to an axis size to get its name.
    negligible_share: a parameter whose gradient norm is below this share of the total, times the
        tolerance, on both sides is listed and not judged.
    """

    tolerance: Optional[float] = None
    norm_tolerance: Optional[float] = None
    factor_tolerance: float = 0.02
    negligible_share: float = 1e-3

    def __post_init__(self) -> None:
        if self.tolerance is not None and not 0.0 < self.tolerance < 0.25:
            raise ValueError(
                f"tolerance must be in (0, 0.25), got {self.tolerance}: a larger one hides a "
                "wrong factor of sqrt(2)"
            )
        for name in ("norm_tolerance", "factor_tolerance"):
            value = getattr(self, name)
            if value is not None and not 0.0 < value < 0.25:
                raise ValueError(f"{name} must be in (0, 0.25), got {value}")
        if not 0.0 <= self.negligible_share < 1.0:
            raise ValueError(f"negligible_share must be in [0, 1), got {self.negligible_share}")


class GradientAlertKind(str, Enum):
    WRONG_FACTOR = "wrong_factor"  # right direction, wrong size
    WRONG_DIRECTION = "wrong_direction"  # no factor repairs it
    ROUNDING = "rounding"  # gone when the same layout runs in a higher precision
    MISSING = "missing"  # only the reference has a gradient
    UNEXPECTED = "unexpected"  # only the parallel run has one
    RANKS_DIFFER = "ranks_differ"  # copies of one parameter got different gradients
    WRONG_NORM = "wrong_norm"  # the reported norm is not the norm of the gradients


@dataclass(frozen=True)
class ParameterStats:
    """One parameter; r is the reference gradient, c the one of the parallel run."""

    name: str
    elements: int
    reference_norm: float
    candidate_norm: float
    relative_error: Optional[float]  # |c - r| / |r|
    ratio: Optional[float]  # <c, r> / <r, r>
    cosine: Optional[float]
    residual: Optional[float]  # what is left of c, relative to |c|, after the best factor
    rank_spread: float  # largest |c on a rank - c on the first rank| / |c on the first rank|
    verdict: str  # "ok", "negligible" or a GradientAlertKind


@dataclass(frozen=True)
class GradientAlert:
    """All parameters with the same fault. ``parameters`` is empty for ``wrong_norm``."""

    kind: GradientAlertKind
    parameters: tuple[str, ...]
    value: float  # the factor, or the largest relative error
    factor: Optional[str]  # its name, e.g. "x4 = sp"
    message: str


@dataclass(frozen=True)
class GradientReport:
    """What :func:`compare_gradients` found."""

    axes: dict[str, int]
    tolerance: float
    parameters: tuple[ParameterStats, ...]
    alerts: tuple[GradientAlert, ...]
    reference_norm: float
    candidate_norm: float
    reported_norm: Optional[float]
    # Set when every judged parameter is off by this one factor: then the layout may be right and
    # the loop sums where the reference averages, or scales the loss.
    uniform_factor: Optional[float]
    schema_version: str = PARALLEL_GRADIENT_SCHEMA_VERSION

    @property
    def passed(self) -> bool:
        """At least one gradient was judged, and nothing is wrong."""

        return not self.alerts and any(p.verdict != "negligible" for p in self.parameters)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""

        out = asdict(self)
        out["parameters"] = list(out["parameters"])
        out["alerts"] = [
            {**a, "kind": a["kind"].value, "parameters": list(a["parameters"])}
            for a in out["alerts"]
        ]
        return out

    def metrics(self, prefix: str = "parallel_gradients/") -> dict[str, float]:
        """Flat numbers for a training logger."""

        errors = [
            p.relative_error
            for p in self.parameters
            if p.relative_error is not None and p.verdict != "negligible"
        ]
        out = {
            f"{prefix}alerts": float(len(self.alerts)),
            f"{prefix}max_relative_error": max(errors, default=0.0),
            f"{prefix}norm_ratio": (
                self.candidate_norm / self.reference_norm if self.reference_norm else 0.0
            ),
        }
        if self.reported_norm is not None and self.candidate_norm:
            out[f"{prefix}reported_norm_ratio"] = self.reported_norm / self.candidate_norm
        return out
