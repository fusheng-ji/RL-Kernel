# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Checks that a training loop's numerics do what the optimizer asked for.

:class:`UpdateCheck` reports, per layer group, how much of each optimizer update the stored weights
kept and how many elements Adam's epsilon holds back. ``docs/validation/training-update-check.md``
describes the use, the thresholds and the limits.
"""

from rl_engine.validation.training_numerics.schema import (
    UPDATE_CHECK_SCHEMA_VERSION,
    GroupUpdateStats,
    UpdateAlert,
    UpdateAlertKind,
    UpdateCheckConfig,
    UpdateCheckReport,
)
from rl_engine.validation.training_numerics.update_check import UpdateCheck

__all__ = [
    "UPDATE_CHECK_SCHEMA_VERSION",
    "GroupUpdateStats",
    "UpdateAlert",
    "UpdateAlertKind",
    "UpdateCheck",
    "UpdateCheckConfig",
    "UpdateCheckReport",
]
