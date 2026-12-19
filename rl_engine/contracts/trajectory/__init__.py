# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared denoising-trajectory contract: canonical digests, sealed artifact, comparison."""

from rl_engine.contracts.trajectory.comparison import compare, input_mismatches, verify_tier
from rl_engine.contracts.trajectory.schema import SCHEMA_VERSION, TrajectoryRecorder, verify

__all__ = [
    "SCHEMA_VERSION",
    "TrajectoryRecorder",
    "compare",
    "input_mismatches",
    "verify",
    "verify_tier",
]
