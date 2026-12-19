# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU stand-in for a launched kernel, so that the gate itself can be tested without a GPU.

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


__all__ = ["LAUNCHES", "host_kernel"]
