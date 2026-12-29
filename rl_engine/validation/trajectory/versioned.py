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
  well-defined behaviour policy. The version is still measured and recorded at every step, so
  weights that are swapped mid-generation leave a record that says so and is refused.
* :func:`recompute` checks each record, refuses what cannot be recomputed exactly (it never
  substitutes another version), installs each needed snapshot and runs the step-0 ratio gate,
  then restores the weights that were installed before.

How far a policy has moved since a sample was generated is a separate question, answered by
:mod:`~rl_engine.validation.trajectory.staleness`.

Refusal reasons (:data:`~rl_engine.contracts.trajectory.policy_record.REFUSALS`) are typed, so a
trainer can count and drop samples by cause.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from rl_engine.contracts.trajectory.policy_record import (
    SnapshotRefused,
    sample_id_of,
    snapshot_sha256,
    version_of,
)
from rl_engine.validation.trajectory.policy import FlowPolicy, Record, Request, SDEWindow, rollout
from rl_engine.validation.trajectory.ratio_gate import ratio_gate, record_problems

RECOMPUTE_SCHEMA = "rlkernel.versioned_recompute.v1"


@dataclass(frozen=True)
class PolicySnapshot:
    version: int
    sha256: str
    scale: float
    tensors: Mapping[str, torch.Tensor] = field(repr=False)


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

    def __init__(self, policy: VersionedPolicy, store: LoraSnapshotStore):
        self.policy, self.store = policy, store
        self._in_flight = False
        self._pending: PolicySnapshot | None = None

    def sync(self, version: int) -> str:
        """Take ``version`` from the store; returns ``"installed"`` or ``"deferred"``.

        A deferred snapshot is held here, so the store may evict it before the batch ends.
        """

        snapshot = self.store.get(version)
        if self._in_flight:
            self._pending = snapshot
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
                snapshot, self._pending = self._pending, None
                self.policy.install(snapshot)


def check_record(record: Record, store: LoraSnapshotStore) -> PolicySnapshot:
    """The snapshot that can recompute ``record`` exactly; raises :class:`SnapshotRefused`."""

    problems = record_problems(record)
    if problems:
        raise SnapshotRefused("invalid_record", "; ".join(problems[:3]))
    if record.policy["base_sha256"] != store.base_sha256:
        raise SnapshotRefused("base_mismatch", "the record and the store have different bases")
    version, sha = version_of(record.artifact)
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
            sample = sample_id_of(record.artifact)
            refused.append({"sample_id": sample, "reason": exc.reason, "detail": exc.detail})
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
    "RECOMPUTE_SCHEMA",
    "LoraSnapshotStore",
    "PolicySnapshot",
    "VersionedEngine",
    "VersionedPolicy",
    "admit",
    "check_record",
    "micro_batches",
    "recompute",
    "restoring",
]
