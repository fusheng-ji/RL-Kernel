# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Read Vidu S3 trajectory ledgers (``Ledger.to_json()``, RFC #1015 row 26 / #1156).

A Vidu ledger is an ordered list of ``(chunk, step, layer, stream, name)`` entries with
dtype, shape and a raw-bytes sha256, plus a per-chunk noise ledger. The reader maps:

* each distinct ``(chunk, step)`` to one shared step record (in first-appearance order;
  ``step == -1`` is the chunk-level record that also carries the chunk's noise draws);
* ``name`` (and ``layer`` when >= 0) to a boundary, ``stream`` to a stream;
* dtype + shape + raw digest to one ``LEDGER_WRAPPED`` digest, so a layout change is a
  different digest, as in the ledger's own ``first_drift``.

Records are sparse (not every boundary exists for every stream and step); the comparison
skips pairs absent on both sides and fails pairs absent on one. Vidu ledgers carry no
sigma grid, so ``sigma_grids`` is ``None``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema


def _boundary(key: Mapping[str, Any]) -> str:
    return key["name"] if int(key["layer"]) < 0 else f"{key['name']}@L{int(key['layer'])}"


def from_vidu_ledger(
    ledger: Mapping[str, Any],
    *,
    state_boundary: str = "latent",
    model: Mapping[str, Any] | None = None,
    solver: Mapping[str, Any] | None = None,
    profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert ``Ledger.to_json()`` output into a sealed shared-contract artifact."""

    order: list[tuple[int, int]] = []
    records: dict[tuple[int, int], dict[str, Any]] = {}
    streams: list[str] = []
    boundaries: list[str] = []

    def record_for(chunk: int, step: int) -> dict[str, Any]:
        pos = (chunk, step)
        if pos not in records:
            order.append(pos)
            records[pos] = {
                "source_key": {"chunk": chunk, "step": step},
                "sigma": None,
                "sigma_next": None,
                "solver_state": {},
                "draws": {},
                "digests": {},
                "dispatch": {},
            }
        return records[pos]

    seen: set[tuple[int, int, int, str, str]] = set()
    for entry in ledger["entries"]:
        key = entry["key"]
        ident = (int(key["chunk"]), int(key["step"]), int(key["layer"]), key["stream"], key["name"])
        if ident in seen:
            raise ValueError(f"duplicate ledger key {ident}")
        seen.add(ident)
        boundary, stream = _boundary(key), key["stream"] or "joint"
        if boundary not in boundaries:
            boundaries.append(boundary)
        if stream not in streams:
            streams.append(stream)
        rec = record_for(int(key["chunk"]), int(key["step"]))
        rec["digests"].setdefault(boundary, {})[stream] = dg.wrap_ledger_digest(
            entry["dtype"], entry["shape"], entry["digest"]
        )
    for draw in ledger.get("noise", []):
        key = draw["key"]
        rec = record_for(int(key["chunk"]), -1)
        rec["draws"][key["name"]] = {
            "sha256": dg.wrap_ledger_digest(draw["dtype"], draw["shape"], draw["digest"]),
            "shape": [int(d) for d in draw["shape"]],
            "dtype": str(draw["dtype"]),
        }
    if not order:
        raise ValueError("empty ledger")
    step_records = []
    for index, pos in enumerate(order):
        rec = records[pos]
        rec["index"] = index
        step_records.append(rec)
    if state_boundary not in boundaries:
        boundaries.append(state_boundary)
    converted = {
        "schema_version": schema.SCHEMA_VERSION,
        "digest_convention": dg.LEDGER_WRAPPED,
        "label": ledger["label"],
        "streams": streams,
        "boundaries": boundaries,
        "state_boundary": state_boundary,
        "num_steps": len(step_records),
        "model": dict(model or {"name": "vidu_s3"}),
        "solver": dict(solver or {"family": "vidu_s3_block_causal"}),
        "profile": dict(profile or {"profile_id": "vidu_s3_source", "dispatch": None}),
        "rng": {"kind": "materialized"},
        "sigma_grids": None,
        "initial_state": {},
        "metadata": {"source_schema": "vidu_s3.ledger"},
        "step_records": step_records,
    }
    return schema.seal_dict(converted)


__all__ = ["from_vidu_ledger"]
