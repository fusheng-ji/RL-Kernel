# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Which policy generated a sample: the block ``metadata["policy"]`` of a rollout's artifact.

The block (``rlkernel.trajectory_policy.v1``) names the policy version and the hash of its weights
when the sample started, and once more **per step**, measured. Only these fields are needed to say
which policy a sample came from. :mod:`rl_engine.validation.trajectory.policy` writes more.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rl_engine.contracts.trajectory import digest as dg

POLICY_SCHEMA = "rlkernel.trajectory_policy.v1"
REFUSALS = (
    "invalid_record",  # broken seal, malformed block, or tensors that do not match their digests
    "base_mismatch",  # generated on another base model
    "mixed_version",  # the weights changed during the trajectory
    "stale",  # older than the staleness window (evicted)
    "unknown_version",  # never published here
    "hash_mismatch",  # the record and the store disagree on this version's weights
    "tampered_snapshot",  # the stored tensors no longer hash to what was published
)


class SnapshotRefused(RuntimeError):
    """A version that cannot be recomputed exactly; ``reason`` is one of :data:`REFUSALS`."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def snapshot_sha256(tensors: Mapping[str, Any], scale: float) -> str:
    """Identity of a LoRA: every tensor's name, dtype, shape and bytes, and the scale."""

    return dg.json_sha256(
        {
            "scale": float(scale).hex(),
            "tensors": {name: dg.tensor_digest(t) for name, t in tensors.items()},
        }
    )


def policy_of(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """The policy block; raises ``invalid_record`` if it is missing or names no version."""

    metadata = artifact.get("metadata")
    policy = metadata.get("policy") if isinstance(metadata, Mapping) else None
    if not isinstance(policy, dict):
        raise SnapshotRefused("invalid_record", "the artifact has no metadata.policy")
    named = {"version", "weights_sha256"}
    missing = sorted((named | {"steps"}) - set(policy))
    if missing:
        raise SnapshotRefused("invalid_record", f"metadata.policy has no {missing}")
    steps = policy["steps"]
    if not isinstance(steps, (list, tuple)) or not all(
        isinstance(s, Mapping) and named <= set(s) for s in steps
    ):
        raise SnapshotRefused("invalid_record", f"metadata.policy.steps need {sorted(named)}")
    return policy


def sample_id_of(artifact: Mapping[str, Any]) -> Any:
    """The sample id, or ``None`` if the block has none or is missing."""

    try:
        return policy_of(artifact).get("sample_id")
    except SnapshotRefused:
        return None


def version_of(artifact: Mapping[str, Any]) -> tuple[int, str]:
    """The single ``(version, sha256)`` of a sample; raises ``mixed_version`` if it has several."""

    policy = policy_of(artifact)
    version, sha = policy["version"], policy["weights_sha256"]
    for k, step in enumerate(policy["steps"]):
        seen = step["version"], step["weights_sha256"]
        if seen != (version, sha):
            raise SnapshotRefused(
                "mixed_version",
                f"started on version {version} ({str(sha)[:12]}), "
                f"step {k} ran version {seen[0]} ({str(seen[1])[:12]})",
            )
    return version, sha


__all__ = [
    "POLICY_SCHEMA",
    "REFUSALS",
    "SnapshotRefused",
    "policy_of",
    "sample_id_of",
    "snapshot_sha256",
    "version_of",
]
