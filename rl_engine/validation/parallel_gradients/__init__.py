# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Checks that a parallel layout computes the gradients one process computes.

Capture the gradients of one sample in one process and in the parallel run, then compare them
parameter by parameter. ``docs/validation/parallel-gradients.md`` describes the use, the tolerances
and the limits.
"""

from rl_engine.validation.parallel_gradients.capture import GradientSnapshot, capture_gradients
from rl_engine.validation.parallel_gradients.compare import compare_gradients, name_factor
from rl_engine.validation.parallel_gradients.probe import ProbeResult, probe_gradients
from rl_engine.validation.parallel_gradients.schema import (
    PARALLEL_GRADIENT_SCHEMA_VERSION,
    GradientAlert,
    GradientAlertKind,
    GradientCheckConfig,
    GradientReport,
    ParameterStats,
)

__all__ = [
    "PARALLEL_GRADIENT_SCHEMA_VERSION",
    "GradientAlert",
    "GradientAlertKind",
    "GradientCheckConfig",
    "GradientReport",
    "GradientSnapshot",
    "ParameterStats",
    "ProbeResult",
    "capture_gradients",
    "compare_gradients",
    "name_factor",
    "probe_gradients",
]
