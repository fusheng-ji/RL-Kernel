# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Snapshot and report of the refit state check. The report's field names are stable."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional

REFIT_STATE_SCHEMA_VERSION = "refit-state-check/v1"


@dataclass(frozen=True)
class TensorRecord:
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    digest: str  # SHA-256 over dtype, shape and bytes


@dataclass(frozen=True)
class StateSnapshot:
    """The state of one process: a rank of the engine, or the client that got the output.

    ``flags`` are the switches and numbers next to the tensors, such as "this adapter is on".

    ``uncovered_*`` counts tensors that are alive in the process, on the devices of the recorded
    ones, but were not reached from the given roots: the check says nothing about them. None means
    they were not counted.
    """

    source: str
    tensors: Mapping[str, TensorRecord] = field(default_factory=dict)
    outputs: Mapping[str, TensorRecord] = field(default_factory=dict)
    flags: Mapping[str, str] = field(default_factory=dict)  # name -> repr of the value
    uncovered_tensors: Optional[int] = None
    uncovered_bytes: Optional[int] = None
    schema_version: str = REFIT_STATE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form, so that ranks and separate runs can be compared later."""

        out = asdict(self)
        for group in ("tensors", "outputs"):
            for record in out[group].values():
                record["shape"] = list(record["shape"])
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateSnapshot:
        version = data.get("schema_version")
        if version != REFIT_STATE_SCHEMA_VERSION:
            raise ValueError(f"expected {REFIT_STATE_SCHEMA_VERSION}, got {version!r}")
        records = {
            group: {
                name: TensorRecord(**{**record, "shape": tuple(record["shape"])})
                for name, record in data[group].items()
            }
            for group in ("tensors", "outputs")
        }
        return cls(**{**data, **records})


class RefitFindingKind(str, Enum):
    OUTPUT_CHANGED = "output_changed"
    TENSOR_CHANGED = "tensor_changed"
    TENSOR_MISSING = "tensor_missing"
    TENSOR_LEFTOVER = "tensor_leftover"
    FLAG_CHANGED = "flag_changed"
    SOURCE_MISSING = "source_missing"


@dataclass(frozen=True)
class RefitFinding:
    """One kind of difference in one process. ``names`` lists every tensor or flag concerned."""

    kind: RefitFindingKind
    source: str
    names: tuple[str, ...]
    # Those of ``names`` that are bitwise what they were before the update. Empty without
    # a ``before`` snapshot.
    stale: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class RefitStateReport:
    """What :func:`compare_states` found. ``findings`` fail the check, ``notes`` do not."""

    findings: tuple[RefitFinding, ...]
    notes: tuple[RefitFinding, ...]
    sources: tuple[str, ...]
    tensors_compared: int
    bytes_compared: int
    outputs_compared: int
    flags_compared: int
    uncovered_bytes: Optional[int]  # largest over the processes of the updated engine
    schema_version: str = REFIT_STATE_SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""

        out = asdict(self)
        for group in ("findings", "notes"):
            out[group] = [
                {
                    **f,
                    "kind": f["kind"].value,
                    "names": list(f["names"]),
                    "stale": list(f["stale"]),
                }
                for f in out[group]
            ]
        out["sources"] = list(out["sources"])
        out["ok"] = self.ok
        return out

    def metrics(self, prefix: str = "refit_state/") -> dict[str, float]:
        """Flat numbers for a training logger."""

        out = {f"{prefix}ok": float(self.ok)}
        for kind in RefitFindingKind:
            found = (*self.findings, *self.notes)
            out[f"{prefix}{kind.value}"] = float(sum(len(f.names) for f in found if f.kind is kind))
        return out
