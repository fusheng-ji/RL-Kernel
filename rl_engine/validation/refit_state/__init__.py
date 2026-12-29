# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Checks that an engine with updated weights equals an engine that started with them.

:func:`snapshot_state` records every tensor and flag an engine holds and a probe output,
:func:`compare_states` compares two such records bit for bit.
``docs/validation/refit-state-check.md`` describes the use and the limits.
"""

from rl_engine.validation.refit_state.compare import compare_states
from rl_engine.validation.refit_state.schema import (
    REFIT_STATE_SCHEMA_VERSION,
    RefitFinding,
    RefitFindingKind,
    RefitStateReport,
    StateSnapshot,
    TensorRecord,
)
from rl_engine.validation.refit_state.snapshot import canonical_name, snapshot_state, tensor_record

__all__ = [
    "REFIT_STATE_SCHEMA_VERSION",
    "RefitFinding",
    "RefitFindingKind",
    "RefitStateReport",
    "StateSnapshot",
    "TensorRecord",
    "canonical_name",
    "compare_states",
    "snapshot_state",
    "tensor_record",
]
