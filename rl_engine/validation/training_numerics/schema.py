# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Config and report of the training update check. The report's field names are stable."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional

UPDATE_CHECK_SCHEMA_VERSION = "training-update-check/v1"


@dataclass(frozen=True)
class UpdateCheckConfig:
    """Thresholds and sample size.

    report_interval: optimizer updates per report (a "window").
    min_updates_to_alert: a shorter window is reported but never raises an alert.
    min_kept_share: alert when a group keeps less than this share of its intended update.
    max_eps_limited_share: alert when epsilon halves the step of more than this share of a group.
    layer_ranges: a stack of numbered layers is split into this many groups.
    tensors_per_group: parameters followed in each group; more of them cost time in every update.
    elements_per_group: elements with an FP32 shadow in each group, over all ranks, split evenly
        over those parameters.
    """

    report_interval: int = 10
    min_updates_to_alert: int = 10
    min_kept_share: float = 0.5
    max_eps_limited_share: float = 0.5
    layer_ranges: int = 3
    tensors_per_group: int = 128
    elements_per_group: int = 524288
    seed: int = 0

    def __post_init__(self) -> None:
        for name in (
            "report_interval",
            "min_updates_to_alert",
            "layer_ranges",
            "tensors_per_group",
            "elements_per_group",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        for name in ("min_kept_share", "max_eps_limited_share"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if self.report_interval < self.min_updates_to_alert:
            raise ValueError(
                f"report_interval={self.report_interval} is shorter than "
                f"min_updates_to_alert={self.min_updates_to_alert}: no report could raise an alert"
            )


@dataclass(frozen=True)
class GroupUpdateStats:
    """One layer group. Shares are in [0, 1] unless noted and are estimated from the sample.

    "Intended" is the update Adam asked for, summed in FP32; "stored" is how the weights changed.
    A share is None when nothing defines it: no intended update, or no element with a gradient.
    """

    group: str
    param_dtype: str
    lr: float  # largest in the group, as is eps
    eps: float
    tensors: int
    sampled_elements: int
    # <stored, intended> / |intended|^2, over this window and since the check was attached.
    # 1 = all of the update arrived, 0 = none. Rounding up can push it above 1.
    kept_share: Optional[float]
    kept_share_total: Optional[float]
    update_cosine: Optional[float]  # direction of the stored against the intended update, window
    intended_update_norm: float  # window, estimate for the whole group
    stored_update_norm: float
    changed_share_total: float  # elements whose stored value differs from the start
    # At this update: elements with sqrt(v_hat) < eps, so Adam moves them less than half as far
    # as with eps = 0. Among elements that have had a gradient.
    eps_limited_share: Optional[float]
    grad_below_eps_share: float  # |g| < eps, zeros included
    zero_gradient_share: float  # sqrt(v_hat) == 0
    gradient_scale: Optional[float]  # geometric mean of sqrt(v_hat); compare it with eps
    mean_step_over_lr: float  # mean |Adam step| / lr, without weight decay


class UpdateAlertKind(str, Enum):
    UPDATE_LOST = "update_lost"
    EPS_LIMITED = "eps_limited"


@dataclass(frozen=True)
class UpdateAlert:
    kind: UpdateAlertKind
    group: str
    value: float
    threshold: float
    message: str
    suggestions: tuple[str, ...]


@dataclass(frozen=True)
class UpdateCheckReport:
    """What :class:`UpdateCheck` found over one window; the same on every rank."""

    update: int  # optimizer updates since the check was attached
    window_updates: int
    groups: tuple[GroupUpdateStats, ...]
    alerts: tuple[UpdateAlert, ...]
    schema_version: str = UPDATE_CHECK_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""

        out = asdict(self)
        out["groups"] = list(out["groups"])
        out["alerts"] = [
            {**a, "kind": a["kind"].value, "suggestions": list(a["suggestions"])}
            for a in out["alerts"]
        ]
        return out

    def metrics(self, prefix: str = "update_check/") -> dict[str, float]:
        """Flat numbers for a training logger: ``<prefix><group>/<field>``."""

        out = {f"{prefix}alerts": float(len(self.alerts))}
        for stats in self.groups:
            for name in ("kept_share", "kept_share_total", "eps_limited_share"):
                value = getattr(stats, name)
                if value is not None:
                    out[f"{prefix}{stats.group}/{name}"] = value
        return out
