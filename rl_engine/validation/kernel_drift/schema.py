# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Report of the kernel drift guard. The report's field names are stable."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

KERNEL_DRIFT_SCHEMA_VERSION = "kernel-drift/v1"


class KernelDriftError(RuntimeError):
    """An operator no longer returns the bits of its baseline."""


@dataclass(frozen=True)
class ProbeDrift:
    """One probe whose output bits changed. The times are single calls and only informative."""

    probe: str
    baseline_digest: str
    digest: str
    baseline_ms: float
    ms: float


@dataclass(frozen=True)
class KernelDriftReport:
    """What one check found.

    skipped: probes that did not run because too little memory was free; they may have drifted.
    unstable: probes left out for good because two baseline runs already differed.
    """

    label: str
    checked: int
    drifted: tuple[ProbeDrift, ...]
    skipped: tuple[str, ...]
    unstable: tuple[str, ...]
    schema_version: str = KERNEL_DRIFT_SCHEMA_VERSION

    @property
    def complete(self) -> bool:
        """Every stable probe ran."""

        return not self.skipped

    def raise_if_drifted(self) -> None:
        if self.drifted:
            worst = max(self.drifted, key=lambda d: d.ms - d.baseline_ms)
            raise KernelDriftError(
                f"{self.label}: {len(self.drifted)} of {self.checked} operators changed their "
                f"output bits, e.g. {worst.probe} ({worst.baseline_ms:.2f} -> {worst.ms:.2f} ms)"
            )

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""

        out = asdict(self)
        out["drifted"] = list(out["drifted"])
        out["skipped"] = list(self.skipped)
        out["unstable"] = list(self.unstable)
        out["complete"] = self.complete
        return out

    def metrics(self, prefix: str = "kernel_drift/") -> dict[str, float]:
        """Flat numbers for a training logger."""

        return {
            f"{prefix}checked": float(self.checked),
            f"{prefix}drifted": float(len(self.drifted)),
            f"{prefix}skipped": float(len(self.skipped)),
        }
