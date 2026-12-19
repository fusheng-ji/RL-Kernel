# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""What a candidate call really ran: launches, device kernels and every other tensor op.

Three independent sources on a GPU: Triton's launch hook (which jitted function), CUPTI
activity records through ``torch.profiler`` (which kernels the device executed) and a dispatch
mode (which ATen ops ran next to them). A fallback shows up in at least one: an ATen compute op
outside a launch, a device kernel the launch hook did not see, or no launch at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.validation.kernel_agent import hostkernel

# allocation, views and metadata: nothing here computes a value
ALLOWED_ATEN = frozenset(
    "empty empty_like new_empty empty_strided view _unsafe_view reshape _reshape_alias expand "
    "slice select narrow unsqueeze squeeze detach alias as_strided lift_fresh permute transpose t "
    "split split_with_sizes unbind chunk unflatten flatten".split()
)


class AtenRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: set[str] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.add(func._schema.name.split("::")[-1])
        return func(*args, **(kwargs or {}))


class Witness:
    """Records one candidate call. ``device_trace`` adds the CUPTI records (GPU only)."""

    def __init__(self, language: str, device_trace: bool) -> None:
        self.language, self.device_trace = language, device_trace
        self.launches: list[str] = []
        self.aten: set[str] = set()
        self.device_kernels: list[str] | None = None

    def _on_launch(self, metadata: Any) -> None:
        self.launches.append(metadata.get()["name"])

    def __enter__(self) -> Witness:
        if self.language == "triton":
            import triton

            self._hooks = triton.knobs.runtime.launch_enter_hook
            self._hooks.add(self._on_launch)
        else:
            hostkernel.LAUNCHES.clear()
        self._profiler = None
        if self.device_trace:
            activity = torch.profiler.ProfilerActivity.CUDA
            self._profiler = torch.profiler.profile(activities=[activity], acc_events=True)
            self._profiler.__enter__()
        self._recorder = AtenRecorder()
        self._recorder.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._recorder.__exit__(*exc)
        self.aten = self._recorder.ops
        if self._profiler is not None:
            torch.cuda.synchronize()
            self._profiler.__exit__(*exc)
            self.device_kernels = sorted(
                e.name
                for e in self._profiler.events()
                if str(e.device_type).endswith("CUDA") and not e.name.startswith(("Memcpy", "Mems"))
            )
        if self.language == "triton":
            self._hooks.remove(self._on_launch)
        else:
            self.launches = list(hostkernel.LAUNCHES)

    def record(self) -> dict[str, Any]:
        return {
            "launches": self.launches,
            "aten": sorted(self.aten),
            "device_kernels": self.device_kernels,
        }


def problems(record: Mapping[str, Any], declared: Iterable[str]) -> list[str]:
    """Why ``record`` does not show the declared kernels and only them."""

    declared = set(declared)
    out = []
    if not record["launches"]:
        out.append("no candidate kernel was launched")
    if unknown := sorted(set(record["launches"]) - declared):
        out.append(f"undeclared launches: {unknown}")
    if compute := sorted(set(record["aten"]) - ALLOWED_ATEN):
        out.append(f"tensor ops outside the candidate kernels: {compute}")
    device = record["device_kernels"]
    if device is not None and sorted(device) != sorted(record["launches"]):
        out.append(f"device ran {sorted(set(device))}, launches were {sorted(record['launches'])}")
    return out


__all__ = ["ALLOWED_ATEN", "AtenRecorder", "Witness", "problems"]
