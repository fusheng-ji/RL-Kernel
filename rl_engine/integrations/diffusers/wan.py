# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Make a stock diffusers Wan transformer independent of the batch it runs in.

In stock Wan the two FP32 linear layers of the timestep MLP see one row for a single sample and
several rows for a batch (or for merged CFG branches). The matrix product then takes another code
path, its last bits change, and the change grows through every block. The switch runs that MLP one
row at a time and pins the attention backend, because two backends do not produce the same bits.
Every other operator stays stock.

Other operators can depend on the batch too: the FFN down projection of very small images, or FP32
LoRA layers. ``check_batch_invariance`` names them, and ``per_sample`` runs the named ones one
sample at a time.

This is a workaround for operators that were *measured* to depend on the batch, not a kernel
contract. Run ``check_batch_invariance`` for each checkpoint, input size, software stack and GPU.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fnmatch import fnmatchcase
from types import TracebackType
from typing import Any

import torch
from torch import Tensor, nn

#: Up to this many rows run directly. More rows (Wan2.2-TI2V passes one timestep per token) are
#: reduced to their distinct values first, which costs one host synchronisation.
DIRECT_ROWS = 16


def _rowwise(forward: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """Return ``forward`` evaluated on ``(1, C)`` inputs, one per row of ``(..., C)``."""

    def run(sample: Tensor, condition: Any = None) -> Tensor:
        if condition is not None:
            raise ValueError("the Wan timestep MLP takes no condition input")
        rows = sample.reshape(-1, sample.shape[-1])
        index = None
        if rows.shape[0] > DIRECT_ROWS and not rows.requires_grad:
            rows, index = torch.unique(rows, dim=0, return_inverse=True)
        out = torch.cat([forward(row) for row in rows.split(1)])
        if index is not None:
            out = out[index]
        return out.reshape(*sample.shape[:-1], out.shape[-1])

    return run


def _samplewise(forward: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """Return ``forward`` evaluated on one entry of the leading dimension at a time."""

    def run(value: Tensor) -> Tensor:
        return torch.cat([forward(part) for part in value.split(1)])

    return run


class WanBatchInvariance:
    """Handle of an applied switch. ``restore()``, or leaving the ``with`` block, undoes it."""

    def __init__(
        self, transformer: nn.Module, attention_backend: str, per_sample: Sequence[str] = ()
    ) -> None:
        embedder = getattr(getattr(transformer, "condition_embedder", None), "time_embedder", None)
        if not isinstance(embedder, nn.Module):
            raise TypeError(
                "expected a diffusers Wan transformer with condition_embedder.time_embedder, "
                f"got {type(transformer).__name__}"
            )
        if "forward" in vars(embedder):
            raise RuntimeError("the timestep MLP is already patched; restore() it first")
        processors: list[Any] = [
            processor
            for processor in (getattr(m, "processor", None) for m in transformer.modules())
            if hasattr(processor, "_attention_backend")
        ]
        if not processors:
            raise TypeError("no attention processor of this transformer has a selectable backend")

        if isinstance(per_sample, str):
            raise TypeError("per_sample takes a sequence of module names, not one string")
        leaves = {
            name: module
            for name, module in transformer.named_modules()
            if next(module.children(), None) is None
        }
        selected: dict[str, nn.Module] = {}
        for pattern in per_sample:
            matches = {n: m for n, m in leaves.items() if fnmatchcase(n, pattern)}
            if not matches:
                raise ValueError(f"per_sample pattern {pattern!r} matches no leaf module")
            selected.update(matches)
        inside = {id(module) for module in embedder.modules()}
        selected = {n: m for n, m in selected.items() if id(m) not in inside}
        if taken := [n for n, m in selected.items() if "forward" in vars(m)]:
            raise RuntimeError(f"these modules already have another forward: {taken}")

        saved = [(processor, processor._attention_backend) for processor in processors]
        # Raises for an unknown or uninstalled backend, before anything else is changed.
        transformer.set_attention_backend(attention_backend)  # type: ignore[operator]
        self.attention_backend = attention_backend
        self.per_sample = tuple(selected)
        self._saved = saved
        embedder.forward = _rowwise(embedder.forward)  # type: ignore[method-assign]
        for module in selected.values():
            module.forward = _samplewise(module.forward)  # type: ignore[method-assign]
        self._patched: list[nn.Module] = [embedder, *selected.values()]

    def restore(self) -> None:
        """Put the stock forwards and the previous attention backends back."""

        if not self._patched:
            return
        for module in self._patched:
            del module.forward
        for processor, backend in self._saved:
            processor._attention_backend = backend
        self._patched = []

    def __enter__(self) -> WanBatchInvariance:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.restore()


def make_wan_batch_invariant(
    transformer: nn.Module, *, attention_backend: str, per_sample: Sequence[str] = ()
) -> WanBatchInvariance:
    """Apply the switch to ``transformer`` in place and return its handle.

    ``attention_backend`` is a diffusers backend name, such as ``"_native_efficient"`` or
    ``"_native_cudnn"``. It has no default because rollout and training only agree when both name
    the same one.

    ``per_sample`` lists further leaf modules, by name or ``fnmatch`` pattern, to run one sample
    at a time. Pass the leaf modules in ``BatchInvarianceReport.differing_operators`` as they are;
    an attention entry cannot be passed, its backend decides.

    The switch covers the forward pass. It does not make gradients repeatable; that
    depends on the attention backend.
    """

    return WanBatchInvariance(transformer, attention_backend, per_sample)
