# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Read MiniMax-H3 trajectory artifacts (``rlkernel.h3.trajectory.v1``, RFC #420).

H3 digests already use the canonical convention, so velocity / latent digests, the FP32
sigma grids and the initial-noise record carry over unchanged. The H3 seal and hash chain
are checked here with the same hashing rules before conversion; the architecture
fingerprint check stays with the H3 module (``minimax_h3.trajectory.verify``), which this
reader does not import. H3 artifacts record no per-step draws or dispatch, so the result
says so explicitly (``rng.kind == "not_recorded"``, no declared dispatch).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema

H3_SCHEMA = "rlkernel.h3.trajectory.v1"
BOUNDARIES = ("velocity", "latent")


def verify_h3_seal(artifact: Mapping[str, Any]) -> None:
    """Seal and chain check of an H3 artifact (no fingerprint check)."""

    if artifact.get("schema_version") != H3_SCHEMA:
        raise ValueError(f"not an H3 trajectory artifact: {artifact.get('schema_version')!r}")
    body = {k: v for k, v in artifact.items() if k != "artifact_sha256"}
    if artifact.get("artifact_sha256") != dg.json_sha256(body):
        raise ValueError("H3 artifact_sha256 does not match the content")
    previous = dg.GENESIS
    for index, record in enumerate(artifact["step_records"]):
        if record["index"] != index:
            raise ValueError(f"H3 step {index}: out-of-order record")
        step_body = {k: v for k, v in record.items() if k != "chain_sha256"}
        if record["chain_sha256"] != dg.chain(previous, step_body):
            raise ValueError(f"H3 step {index}: hash chain broken")
        previous = record["chain_sha256"]


def from_h3(
    artifact: Mapping[str, Any], *, profile: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Convert a sealed H3 artifact into a sealed shared-contract artifact."""

    verify_h3_seal(artifact)
    streams = list(artifact["modalities"])
    records = [
        {
            "index": r["index"],
            "sigma": dict(r["sigma"]),
            "sigma_next": dict(r["sigma_next"]),
            "solver_state": {},
            "draws": {},
            "digests": {
                "velocity": dict(r["velocity_sha256"]),
                "latent": dict(r["latent_sha256"]),
            },
            "dispatch": {},
        }
        for r in artifact["step_records"]
    ]
    converted = {
        "schema_version": schema.SCHEMA_VERSION,
        "digest_convention": dg.CANONICAL,
        "label": artifact["label"],
        "streams": streams,
        "boundaries": list(BOUNDARIES),
        "state_boundary": "latent",
        "num_steps": artifact["steps"],
        "model": {
            "name": "minimax_h3",
            "variant": artifact["variant"],
            "architecture_fingerprint_sha256": artifact["architecture_fingerprint_sha256"],
        },
        "solver": {
            "family": "h3_flow",
            "num_steps": artifact["steps"],
            "shifts": dict(artifact["shifts"]),
            "seed": artifact["seed"],
        },
        "profile": dict(profile or {"profile_id": "h3_source", "dispatch": None}),
        "rng": {"kind": "not_recorded"},
        "sigma_grids": {s: list(artifact["sigma_grids"][s]) for s in streams},
        "initial_state": {s: dict(artifact["initial_noise"][s]) for s in streams},
        "metadata": {
            "source_schema": H3_SCHEMA,
            "source_artifact_sha256": artifact["artifact_sha256"],
            "operator_trace_sha256": artifact.get("operator_trace_sha256", ""),
            "source_metadata": dict(artifact.get("metadata", {})),
        },
        "step_records": records,
    }
    return schema.seal_dict(converted)


def h3_tensors(tensors: Mapping[str, Any]) -> dict[str, Any]:
    """H3 kept tensors use the same ``step.kind.modality`` keys; initial noise is -1.latent."""

    return dict(tensors)


__all__ = ["H3_SCHEMA", "from_h3", "h3_tensors", "verify_h3_seal"]
