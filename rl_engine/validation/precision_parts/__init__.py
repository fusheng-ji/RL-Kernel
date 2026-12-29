# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check that a model's rotary tables, time embeddings and weights arrive as in a reference.

Trainers, loaders and exporters round such parts to BF16 without an error.
``docs/validation/precision-parts.md`` describes the use and the limits.
"""

from rl_engine.validation.precision_parts.compare import (
    PartDifference,
    PartReport,
    TableMatch,
    compare_parts,
    match_tables,
)
from rl_engine.validation.precision_parts.record import Part, PartRecord, record_parts

__all__ = [
    "Part",
    "PartDifference",
    "PartRecord",
    "PartReport",
    "TableMatch",
    "compare_parts",
    "match_tables",
    "record_parts",
]
