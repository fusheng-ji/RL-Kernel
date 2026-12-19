# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned trajectories for asynchronous diffusion RL: LoRA snapshots and exact recompute.

In asynchronous RL the trainer has moved on when a sample arrives. Its old log-probs belong to
the version that generated it, so they can only be checked (or recomputed) with *that* version's
weights. Three parts:

* :class:`LoraSnapshotStore` keeps the LoRA of the last ``max_staleness + 1`` versions, keyed by
  version and SHA-256. Older ones are evicted; every read hashes the tensors again.
* :class:`VersionedEngine` generates with **one version per trajectory**: a weight sync that
  lands while a batch is in flight is published at once but installed only when the batch ends.
  One version means one snapshot and one forward per recompute, and the sample has a single
  well-defined behaviour policy. The version is still measured and recorded at every step, so an
  engine that swaps weights mid-generation (``on_sync="swap"``, for comparison only) produces a
  record that says so and is refused.
* :func:`recompute` checks each record, refuses what cannot be recomputed exactly (it never
  substitutes another version), installs each needed snapshot and runs the step-0 ratio gate,
  then restores the weights that were installed before.

How far a policy has moved since a sample was generated is a separate question, answered by
:mod:`~rl_engine.validation.trajectory.staleness`.

Refusal reasons (:data:`REFUSALS`) are typed, so a trainer can count and drop samples by cause.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.validation.trajectory.policy import (
    POLICY_SCHEMA,
    FlowPolicy,
    Record,
    Request,
    SDEWindow,
    rollout,
)
from rl_engine.validation.trajectory.ratio_gate import ratio_gate, record_problems

RECOMPUTE_SCHEMA = "rlkernel.versioned_recompute.v1"
REFUSALS = (
    "invalid_record",  # broken seal, or tensors that do not match their digests
    "base_mismatch",  # generated on another base model
    "mixed_version",  # the weights changed during the trajectory
    "stale",  # older than the staleness window (evicted)
    "unknown_version",  # never published here
    "hash_mismatch",  # the record and the store disagree on this version's weights
    "tampered_snapshot",  # the stored tensors no longer hash to what was published
)
ON_SYNC = ("pin", "swap")


class SnapshotRefused(RuntimeError):
    """A version that cannot be recomputed exactly; ``reason`` is one of :data:`REFUSALS`."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def snapshot_sha256(tensors: Mapping[str, torch.Tensor], scale: float) -> str:
    """Identity of a LoRA: every tensor's name, dtype, shape and bytes, and the scale."""

    return dg.json_sha256(
        {
            "scale": float(scale).hex(),
            "tensors": {name: dg.tensor_digest(t) for name, t in tensors.items()},
        }
    )


@dataclass(frozen=True)
class PolicySnapshot:
    version: int
    sha256: str
    scale: float
    tensors: Mapping[str, torch.Tensor] = field(repr=False)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors.values())


class VersionedPolicy(FlowPolicy, Protocol):
    scale: float
    lora: Mapping[str, torch.Tensor]

    def install(self, snapshot: PolicySnapshot) -> None:
        """Make ``snapshot`` the policy's weights (``scale`` / ``lora`` then return them)."""


class LoraSnapshotStore:
    """CPU copies of the last ``max_staleness + 1`` published LoRA versions."""

    def __init__(self, base_sha256: str, *, max_staleness: int):
        if max_staleness < 0:
            raise ValueError("max_staleness must be >= 0")
        self.base_sha256, self.max_staleness = base_sha256, max_staleness
        self._held: dict[int, PolicySnapshot] = {}
        self._latest: int | None = None
        self._evicted: set[int] = set()

    @property
    def latest(self) -> int:
        if self._latest is None:
            raise SnapshotRefused("unknown_version", "nothing was published")
        return self._latest

    def versions(self) -> list[int]:
        return sorted(self._held)

    def nbytes(self) -> int:
        return sum(s.nbytes() for s in self._held.values())

    def publish(
        self, version: int, tensors: Mapping[str, torch.Tensor], scale: float
    ) -> PolicySnapshot:
        """Copy and hash the weights of ``version`` (strictly increasing), then evict."""

        if self._latest is not None and version <= self._latest:
            raise ValueError(f"version {version} is not newer than {self._latest}")
        held = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in tensors.items()}
        snapshot = PolicySnapshot(version, snapshot_sha256(held, scale), float(scale), held)
        self._held[version] = snapshot
        self._latest = version
        for old in [v for v in self._held if version - v > self.max_staleness]:
            del self._held[old]
            self._evicted.add(old)
        return snapshot

    def get(self, version: int, sha256: str | None = None) -> PolicySnapshot:
        """The snapshot of ``version``, hashed again; raises :class:`SnapshotRefused`."""

        if version not in self._held:
            if version in self._evicted:
                raise SnapshotRefused(
                    "stale",
                    f"version {version} is {self.latest - version} behind {self.latest}, "
                    f"the window is {self.max_staleness}",
                )
            raise SnapshotRefused("unknown_version", f"version {version} was never published")
        snapshot = self._held[version]
        if sha256 is not None and sha256 != snapshot.sha256:
            raise SnapshotRefused(
                "hash_mismatch",
                f"version {version}: record {sha256[:12]}, store {snapshot.sha256[:12]}",
            )
        if snapshot_sha256(snapshot.tensors, snapshot.scale) != snapshot.sha256:
            raise SnapshotRefused(
                "tampered_snapshot", f"version {version} no longer hashes to {snapshot.sha256[:12]}"
            )
        return snapshot

    # --- another process (a trainer that is not the rollout) ---------------------------------

    def save(self, directory: Path) -> None:
        from safetensors.torch import save_file

        directory.mkdir(parents=True, exist_ok=True)
        index = {
            "base_sha256": self.base_sha256,
            "max_staleness": self.max_staleness,
            "latest": self._latest,
            "evicted": sorted(self._evicted),
            "snapshots": {
                str(v): {"sha256": s.sha256, "scale": s.scale.hex()} for v, s in self._held.items()
            },
        }
        for version, snapshot in self._held.items():
            save_file(dict(snapshot.tensors), str(directory / f"v{version}.safetensors"))
        (directory / "index.json").write_text(json.dumps(index, indent=1) + "\n")

    @classmethod
    def load(cls, directory: Path) -> LoraSnapshotStore:
        """Read a saved store. Contents are verified by :meth:`get`, not here."""

        from safetensors.torch import load_file

        index = json.loads((directory / "index.json").read_text())
        store = cls(index["base_sha256"], max_staleness=index["max_staleness"])
        store._latest = index["latest"]
        store._evicted = set(index["evicted"])
        for version, meta in index["snapshots"].items():
            tensors = load_file(str(directory / f"v{version}.safetensors"))
            store._held[int(version)] = PolicySnapshot(
                int(version), meta["sha256"], float.fromhex(meta["scale"]), tensors
            )
        return store


class VersionedEngine:
    """A rollout engine that takes weight syncs at any time (see the module docstring)."""

    def __init__(self, policy: VersionedPolicy, store: LoraSnapshotStore, *, on_sync: str = "pin"):
        if on_sync not in ON_SYNC:
            raise ValueError(f"on_sync must be one of {ON_SYNC}")
        self.policy, self.store, self.on_sync = policy, store, on_sync
        self._in_flight = False
        self._pending: int | None = None

    def sync(self, version: int) -> str:
        """Take ``version`` from the store; returns ``"installed"`` or ``"deferred"``."""

        snapshot = self.store.get(version)
        if self._in_flight and self.on_sync == "pin":
            self._pending = version
            return "deferred"
        self.policy.install(snapshot)
        return "installed"

    def generate(
        self,
        requests: Sequence[Request],
        window: SDEWindow,
        *,
        profile_id: str,
        before_step: Callable[[int], None] | None = None,
    ) -> list[Record]:
        """One batch on the version installed now. ``before_step`` may call :meth:`sync`."""

        self._in_flight = True
        try:
            return rollout(
                self.policy,
                requests,
                window,
                profile_id=profile_id,
                before_step=before_step,
                latest_version=lambda: self.store.latest,
            )
        finally:
            self._in_flight = False
            if self._pending is not None:
                version, self._pending = self._pending, None
                self.sync(version)


def version_of(record: Record) -> tuple[int, str]:
    """The single ``(version, sha256)`` of a record; raises ``mixed_version`` if it has several."""

    policy = record.policy
    measured = [(s["version"], s["weights_sha256"]) for s in policy["steps"]]
    declared = (policy["version"], policy["weights_sha256"])
    for k, seen in enumerate(measured):
        if seen != declared:
            raise SnapshotRefused(
                "mixed_version",
                f"started on version {declared[0]} ({declared[1][:12]}), "
                f"step {k} ran version {seen[0]} ({seen[1][:12]})",
            )
    return declared


def check_record(record: Record, store: LoraSnapshotStore) -> PolicySnapshot:
    """The snapshot that can recompute ``record`` exactly; raises :class:`SnapshotRefused`."""

    problems = record_problems(record)
    if problems:
        raise SnapshotRefused("invalid_record", "; ".join(problems[:3]))
    if record.policy["schema"] != POLICY_SCHEMA:
        raise SnapshotRefused("invalid_record", f"policy schema {record.policy['schema']!r}")
    if record.policy["base_sha256"] != store.base_sha256:
        raise SnapshotRefused("base_mismatch", "the record and the store have different bases")
    version, sha = version_of(record)
    lag = record.policy["version_lag"]
    if lag is not None and not 0 <= lag <= store.latest - version:
        raise SnapshotRefused(
            "invalid_record",
            f"version {version} claims a lag of {lag}, the newest version is {store.latest}",
        )
    return store.get(version, sha)


def admit(
    records: Sequence[Record], store: LoraSnapshotStore
) -> tuple[dict[int, tuple[PolicySnapshot, list[Record]]], list[dict[str, Any]]]:
    """``(accepted records by version, refused records with their reasons)``."""

    refused: list[dict[str, Any]] = []
    accepted: dict[int, tuple[PolicySnapshot, list[Record]]] = {}
    for record in records:
        try:
            snapshot = check_record(record, store)
        except SnapshotRefused as exc:
            refused.append(
                {"sample_id": record.sample_id, "reason": exc.reason, "detail": exc.detail}
            )
            continue
        accepted.setdefault(snapshot.version, (snapshot, []))[1].append(record)
    return dict(sorted(accepted.items())), refused


@contextmanager
def restoring(policy: VersionedPolicy) -> Iterator[int]:
    """Put the weights installed now back afterwards, also after an error; yields their version."""

    version, sha = policy.policy_witness()
    held = {k: v.detach().to("cpu", copy=True) for k, v in policy.lora.items()}
    current = PolicySnapshot(version, sha, float(policy.scale), held)
    try:
        yield version
    finally:
        policy.install(current)
    if policy.policy_witness() != (version, sha):
        raise RuntimeError("the weights installed before the recompute were not restored")


def micro_batches(records: Sequence[Record], size: int) -> list[list[int]]:
    ids = [r.sample_id for r in records]
    return [ids[i : i + size] for i in range(0, len(ids), size)]


def recompute(
    policy: VersionedPolicy,
    records: Sequence[Record],
    store: LoraSnapshotStore,
    *,
    profile_id: str,
    micro_batch: int = 1,
    grad: bool = False,
) -> dict[str, Any]:
    """Recompute every record at its own version; the verdict passes only if all are exact.

    Records of one version share micro-batches of up to ``micro_batch`` rows; versions are never
    mixed in a batch. A refused record is listed with its reason and is not recomputed.
    """

    accepted, refused = admit(records, store)
    versions: dict[str, Any] = {}
    with restoring(policy) as installed:
        for version, (snapshot, group) in accepted.items():
            policy.install(snapshot)
            batches = micro_batches(group, micro_batch)
            report = ratio_gate(policy, group, batches, profile_id=profile_id, grad=grad)
            versions[str(version)] = {"lag": store.latest - version, "gate": report}
    exact = all(v["gate"]["verdict"] == "pass" for v in versions.values())
    return {
        "schema_version": RECOMPUTE_SCHEMA,
        "verdict": "pass" if versions and exact and not refused else "fail",
        "latest_version": store.latest,
        "held_versions": store.versions(),
        "installed_version": installed,
        "recomputed": sum(len(g) for _, g in accepted.values()),
        "refused": refused,
        "versions": versions,
    }


__all__ = [
    "ON_SYNC",
    "RECOMPUTE_SCHEMA",
    "REFUSALS",
    "LoraSnapshotStore",
    "PolicySnapshot",
    "SnapshotRefused",
    "VersionedEngine",
    "VersionedPolicy",
    "admit",
    "check_record",
    "micro_batches",
    "recompute",
    "restoring",
    "snapshot_sha256",
    "version_of",
]
