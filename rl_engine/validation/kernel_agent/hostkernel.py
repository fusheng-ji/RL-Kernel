# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU stand-in for a launched kernel, so that the gate itself can be tested without a GPU,
and the pinned reduction order written out for it.

A ``host_kernel`` body counts as one launch under its own name. Tensor work outside such a body
counts as a fallback, as tensor work outside a Triton launch does on a GPU. The evaluator
accepts the ``host`` language on CPU only.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch

LAUNCHES: list[str] = []


def host_kernel(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def launch(*args: Any, **kwargs: Any) -> Any:
        LAUNCHES.append(fn.__name__)
        # leaves the recording modes (``witness.AtenRecorder``) for the duration of the body
        with torch.utils._python_dispatch._disable_current_modes():
            return fn(*args, **kwargs)

    return launch


def _halves(acc: torch.Tensor) -> torch.Tensor:
    while acc.shape[-1] > 1:
        acc = acc.unflatten(-1, (2, -1))
        acc = acc[..., 0, :] + acc[..., 1, :]
    return acc[..., 0]


def lane_sum(terms: torch.Tensor) -> torch.Tensor:
    """Sum FP32 ``terms`` over the last axis in the order of PyTorch's CUDA RMSNorm kernel.

    128 lanes take 4-element vectors round-robin and add in order; then lanes fold by halves
    within each group of 32 (16, 8, 4, 2, 1), then the groups fold by halves.
    """

    n = terms.shape[-1]
    lanes = min(128, n // 4)
    if lanes % 32 or n % (4 * lanes):
        raise ValueError(f"unsupported norm width {n}")
    x = terms.unflatten(-1, (n // (4 * lanes), lanes, 4))
    acc = torch.zeros_like(x[..., 0, :, 0])
    for i in range(x.shape[-3]):
        for e in range(4):
            acc = acc + x[..., i, :, e]
    return _halves(_halves(acc.unflatten(-1, (lanes // 32, 32))))


__all__ = ["LAUNCHES", "host_kernel", "lane_sum"]
