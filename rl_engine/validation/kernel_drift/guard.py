# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compares fixed operator calls with a baseline over the life of a process."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.validation.kernel_drift.probes import Probe, record_probes, tensor_digest
from rl_engine.validation.kernel_drift.schema import KernelDriftReport, ProbeDrift

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Baseline:
    digest: str
    ms: float
    needed_bytes: int  # peak memory of the probe: inputs, output, workspace and digest


class KernelDriftGuard:
    """Replays a job's operators after events that can change their kernels.

    Create it in the thread that runs the operators, after warm-up and while memory is plentiful::

        guard = KernelDriftGuard.record(lambda: vae.decode(latents))
        ...
        guard.check("after wake-up").raise_if_drifted()

    cuDNN's plan cache belongs to a thread, so :meth:`check` refuses to run in another one. A probe
    that is short of memory would itself make the kernel switch; it is skipped and reported.
    """

    def __init__(self, probes: Sequence[Probe], *, memory_margin_bytes: int = 256 << 20) -> None:
        if not probes:
            raise ValueError("no probes: the recorded call ran no followed operator")
        self.memory_margin_bytes = memory_margin_bytes
        self._thread = threading.current_thread()
        self._baseline: dict[str, _Baseline] = {}
        self._probes = {probe.name: probe for probe in probes}
        unstable = []
        for name, probe in self._probes.items():
            first, second = self._run(probe, measure=True), self._run(probe)
            if first.digest == second.digest:
                self._baseline[name] = _Baseline(first.digest, second.ms, first.needed_bytes)
            else:
                unstable.append(name)
        if not self._baseline:
            raise ValueError(f"no probe repeats its own output, nothing to follow: {unstable}")
        self._unstable = tuple(unstable)
        if unstable:
            logger.warning("kernel drift guard: not reproducible, left out: %s", unstable)

    @classmethod
    def record(cls, fn: Callable[[], Any], **options: Any) -> KernelDriftGuard:
        """Follow every distinct convolution, attention and GroupNorm call of ``fn()``."""

        return cls(record_probes(fn), **options)

    @property
    def digests(self) -> dict[str, str]:
        """Baseline digests. Equal in two processes when their operators run the same kernels."""

        return {name: b.digest for name, b in self._baseline.items()}

    def check(self, label: str) -> KernelDriftReport:
        """Run every stable probe that fits in memory and compare it with the baseline."""

        if threading.current_thread() is not self._thread:
            raise RuntimeError(
                "KernelDriftGuard.check must run in the thread that created the guard "
                f"({self._thread.name}): cuDNN caches its plans per thread"
            )
        free = self._free_bytes() - self.memory_margin_bytes
        drifted, skipped = [], []
        for name, base in self._baseline.items():
            if base.needed_bytes > free:
                skipped.append(name)
                continue
            now = self._run(self._probes[name])
            if now.digest != base.digest:
                drifted.append(ProbeDrift(name, base.digest, now.digest, base.ms, now.ms))
        report = KernelDriftReport(
            label=label,
            checked=len(self._baseline) - len(skipped),
            drifted=tuple(drifted),
            skipped=tuple(skipped),
            unstable=self._unstable,
        )
        if drifted:
            logger.warning(
                "kernel drift at %s: %s", label, "; ".join(d.probe for d in report.drifted)
            )
        if skipped:
            logger.warning(
                "kernel drift guard at %s: %d of %d probes skipped, too little free memory",
                label,
                len(skipped),
                len(self._baseline),
            )
        return report

    def _cuda(self) -> bool:
        return any(
            getattr(a, "device", "").startswith("cuda")
            for probe in self._probes.values()
            for a in probe.args
        )

    def _free_bytes(self) -> float:
        """Memory PyTorch can still get, after returning its unused cache to the driver."""

        if not self._cuda():
            return float("inf")
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        cap = getattr(torch.cuda, "get_per_process_memory_fraction", lambda: 1.0)()
        return float(min(free, cap * total - torch.cuda.memory_reserved()))

    def _run(self, probe: Probe, *, measure: bool = False) -> _Baseline:
        """One observation. ``measure`` also resets PyTorch's peak memory statistics."""

        cuda = self._cuda()
        before = torch.cuda.memory_allocated() if cuda else 0
        if cuda and measure:
            torch.cuda.reset_peak_memory_stats()
        args = probe.tensors()
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = probe.run(args)
        if cuda:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1e3
        del args
        digest = tensor_digest(out)
        needed = torch.cuda.max_memory_allocated() - before if cuda and measure else 0
        return _Baseline(digest, ms, needed)
