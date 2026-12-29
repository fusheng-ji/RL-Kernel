# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check a gradient against the loss of the same parallel run, without a one-process reference."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import torch


@dataclass(frozen=True)
class ProbeResult:
    """Slope of the loss along random directions of one parameter."""

    name: str
    measured: tuple[float, ...]  # central differences of the loss with the given step
    halved: tuple[float, ...]  # the same with half the step
    predicted: tuple[float, ...]  # <gradient, direction>

    @property
    def relative_error(self) -> float:
        """|predicted - measured| / |measured| over all directions."""

        return _distance(self.predicted, self.measured)

    @property
    def uncertainty(self) -> float:
        """How far the two step sizes disagree. An error that is not clearly larger says nothing:
        choose another step."""

        return _distance(self.halved, self.measured)


def _distance(values: tuple[float, ...], reference: tuple[float, ...]) -> float:
    gap, size = math.dist(values, reference), math.hypot(*reference)
    return gap / size if size > 0 else (0.0 if gap == 0 else math.inf)


@torch.no_grad()
def probe_gradients(
    loss: Callable[[], torch.Tensor],
    parameters: Mapping[str, torch.Tensor],
    gradients: Mapping[str, Optional[torch.Tensor]],
    *,
    step: float = 1e-2,
    directions: int = 3,
    seed: int = 0,
) -> dict[str, ProbeResult]:
    """Move each of ``parameters`` along random directions and compare the change of ``loss()``.

    For a second opinion on a few suspicious parameters: every direction costs four forward passes.
    The forward must be right and the model in FP64. ``step`` is relative to the parameter's norm.
    Many models compute norms and time embeddings in FP32 whatever the dtype of the weights, which
    drowns small steps in rounding; compare ``relative_error`` with ``uncertainty``.

    In a parallel run every rank calls it together, with whole parameters and the same whole
    ``gradients``; the directions are the same on every rank and the parameters are put back.
    """

    results = {}
    for name, param in parameters.items():
        if param.dtype != torch.float64:
            raise TypeError(f"{name}: the probe needs FP64 parameters, got {param.dtype}")
        grad = gradients.get(name)
        generator = torch.Generator().manual_seed(seed ^ zlib.crc32(name.encode()))
        before = param.detach().clone()
        size = step * (before.norm().item() or 1.0)
        slopes: dict[float, list[float]] = {size: [], size / 2: []}
        predicted = []
        for _ in range(directions):
            direction = torch.randn(param.shape, generator=generator, dtype=param.dtype)
            direction = (direction / direction.norm()).to(param.device)
            for h, measured in slopes.items():
                sides = []
                for sign in (1.0, -1.0):
                    param.copy_(before + sign * h * direction)
                    sides.append(float(loss()))
                measured.append((sides[0] - sides[1]) / (2 * h))
            param.copy_(before)
            predicted.append(0.0 if grad is None else (grad.to(direction) * direction).sum().item())
        results[name] = ProbeResult(
            name, tuple(slopes[size]), tuple(slopes[size / 2]), tuple(predicted)
        )
    return results
