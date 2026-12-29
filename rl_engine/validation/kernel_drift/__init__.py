# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Notices when an operator silently switches to another kernel during a process's life.

:class:`KernelDriftGuard` replays a job's own convolution, attention and GroupNorm calls on fixed
data and compares the output bits with a baseline from the same thread.
``docs/validation/kernel-drift.md`` describes the use and the limits.
"""

from rl_engine.validation.kernel_drift.guard import KernelDriftGuard
from rl_engine.validation.kernel_drift.probes import Probe, TensorSpec, record_probes
from rl_engine.validation.kernel_drift.schema import (
    KERNEL_DRIFT_SCHEMA_VERSION,
    KernelDriftError,
    KernelDriftReport,
    ProbeDrift,
)

__all__ = [
    "KERNEL_DRIFT_SCHEMA_VERSION",
    "KernelDriftError",
    "KernelDriftGuard",
    "KernelDriftReport",
    "Probe",
    "ProbeDrift",
    "TensorSpec",
    "record_probes",
]
