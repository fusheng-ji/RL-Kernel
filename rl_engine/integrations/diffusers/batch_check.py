# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Find the operators whose output for one sample depends on the rest of the batch.

``check_batch_invariance`` runs every sample alone and then all of them as one batch. During the
batched run it feeds each leaf module and each ``scaled_dot_product_attention`` call its own inputs
again, one sample at a time, and compares the bits. An operator is therefore judged on equal
inputs, so a difference is its own and not inherited from an earlier layer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

from rl_engine.validation.common.batch_invariance import bits_equal

__all__ = [
    "BatchInvarianceReport",
    "OperatorResult",
    "SampleResult",
    "check_batch_invariance",
    "stack_samples",
]


@dataclass
class OperatorResult:
    """Comparison of one operator over all its calls in the batched run."""

    name: str
    kind: str
    calls: int = 0
    differing_calls: int = 0
    max_relative_rms: float = 0.0


@dataclass(frozen=True)
class SampleResult:
    """Model output of one sample: alone against inside the batch."""

    equal: bool
    differing_fraction: float
    relative_rms: float


@dataclass(frozen=True)
class BatchInvarianceReport:
    """Result of :func:`check_batch_invariance`, valid only for ``environment`` and these inputs."""

    samples: tuple[SampleResult, ...]
    operators: tuple[OperatorResult, ...]
    not_checked: tuple[str, ...]  # operators with a call that was not checked
    environment: Mapping[str, Any] = field(default_factory=dict)

    @property
    def batch_invariant(self) -> bool:
        """Whether every sample has the same output bits alone and in the batch."""

        return all(sample.equal for sample in self.samples)

    @property
    def differing_operators(self) -> tuple[OperatorResult, ...]:
        """Operators that depend on the batch, in execution order."""

        return tuple(op for op in self.operators if op.differing_calls)

    @property
    def unexplained(self) -> bool:
        """Whether outputs differ although no checked operator does."""

        return not self.batch_invariant and not self.differing_operators

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form."""

        return {
            "batch_invariant": self.batch_invariant,
            "unexplained": self.unexplained,
            "samples": [asdict(sample) for sample in self.samples],
            "differing_operators": [asdict(op) for op in self.differing_operators],
            "operators_checked": len(self.operators),
            "not_checked": list(self.not_checked),
            "environment": dict(self.environment),
        }


def _relative_rms(value: Tensor, reference: Tensor) -> float:
    value, reference = value.double(), reference.double()
    error = (value - reference).square().mean().sqrt()
    return float(error / reference.square().mean().sqrt().clamp_min(1e-300))


def _first_tensor(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], Tensor):
        return output[0]
    sample = getattr(output, "sample", None)
    if isinstance(sample, Tensor):
        return sample
    raise TypeError(f"cannot find an output tensor in {type(output).__name__}")


class _Recorder(TorchFunctionMode):
    """Re-run operators per sample while the batched forward is in progress."""

    def __init__(self, batch: int) -> None:
        super().__init__()
        self.batch = batch
        self.path: list[str] = []
        self.operators: dict[str, OperatorResult] = {}
        self.checked: set[str] = set()
        self.unchecked: dict[str, None] = {}

    def _splits(self, value: Any) -> bool:
        return isinstance(value, Tensor) and value.dim() > 0 and value.shape[0] == self.batch

    def _compare(self, name: str, kind: str, batched: Tensor, alone: Tensor) -> None:
        result = self.operators.setdefault(name, OperatorResult(name, kind))
        result.calls += 1
        if not bits_equal(batched, alone):
            result.differing_calls += 1
            result.max_relative_rms = max(result.max_relative_rms, _relative_rms(batched, alone))

    def leaf(self, name: str, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        """Forward hook body. ``module.forward`` is called directly, so hooks do not recurse."""

        if len(args) != 1 or not isinstance(args[0], Tensor) or not isinstance(output, Tensor):
            self.unchecked[name] = None
            return
        rows = args[0].shape[0] if args[0].dim() else 0
        # Inputs flattened over tokens keep the samples in contiguous, equally long blocks.
        if rows < self.batch or rows % self.batch or output.shape[:1] != (rows,):
            self.unchecked[name] = None
            return
        parts = args[0].split(rows // self.batch)
        self._compare(
            name, type(module).__name__, output, torch.cat([module.forward(p) for p in parts])
        )

    def __torch_function__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        if func is F.scaled_dot_product_attention:
            name = f"{self.path[-1] if self.path else 'model'}.scaled_dot_product_attention"
            named = {**dict(zip(("query", "key", "value", "attn_mask"), args)), **kwargs}
            if len(args) <= 4 and all(self._splits(named[k]) for k in ("query", "key", "value")):
                alone = [
                    func(**{k: v[i : i + 1] if self._splits(v) else v for k, v in named.items()})
                    for i in range(self.batch)
                ]
                self._compare(name, "scaled_dot_product_attention", output, torch.cat(alone))
            else:
                self.unchecked[name] = None
        return output


def _environment(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {"torch": torch.__version__, "device": str(device.type)}
    if device.type == "cuda":
        info |= {
            "gpu": torch.cuda.get_device_name(device),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        }
    return info


def stack_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The keyword arguments of one call with all ``samples`` as rows of the batch."""

    odd = {key for sample in samples for key in sample.keys() ^ samples[0].keys()}
    if odd:
        raise ValueError(f"every sample needs the same arguments; {sorted(odd)} are not in all")
    batch: dict[str, Any] = {}
    for key, first in samples[0].items():
        values = [sample[key] for sample in samples]
        if isinstance(first, Tensor):
            if any(v.dim() == 0 or v.shape[0] != 1 for v in values):
                raise ValueError(f"{key!r} must have a leading dimension of one in every sample")
            batch[key] = torch.cat(values)
        elif any(v != first for v in values):
            raise ValueError(f"{key!r} is not a tensor and differs between samples")
        else:
            batch[key] = first
    return batch


@torch.no_grad()
def check_batch_invariance(
    model: nn.Module, samples: Sequence[Mapping[str, Any]]
) -> BatchInvarianceReport:
    """Compare ``model`` on each of ``samples`` alone and on all of them as one batch.

    Each sample holds the keyword arguments of one call. Tensors have a leading dimension of one
    and are concatenated for the batch; other values must be equal in all samples. To check merged
    CFG, pass the conditional and unconditional inputs as two samples.

    Modules called with anything but one tensor, and operators outside leaf modules other than
    ``scaled_dot_product_attention``, are not checked one by one. ``unexplained`` reports a
    difference that comes from them.
    """

    if len(samples) < 2:
        raise ValueError("batch invariance needs at least two samples")
    batch = stack_samples(samples)
    if any(isinstance(m, nn.Dropout) and m.training and m.p > 0 for m in model.modules()):
        raise ValueError("active dropout makes the comparison meaningless; call model.eval()")

    alone = [_first_tensor(model(**sample)) for sample in samples]
    for sample, output in zip(samples, alone):
        if not bits_equal(output, _first_tensor(model(**sample))):
            raise RuntimeError("the model does not repeat its own output; fix that first")

    recorder = _Recorder(len(samples))
    handles = []
    for name, module in model.named_modules():
        if next(module.children(), None) is None:

            def leaf(m, args, output, name=name):
                recorder.leaf(name, m, args, output)

            handles.append(module.register_forward_hook(leaf))
        else:

            def enter(m, args, name=name):
                recorder.path.append(name or "model")

            def leave(m, args, output):
                recorder.path.pop()

            handles.append(module.register_forward_pre_hook(enter))
            handles.append(module.register_forward_hook(leave))
    try:
        with recorder:
            batched = _first_tensor(model(**batch))
    finally:
        for handle in handles:
            handle.remove()

    if batched.shape[0] != len(samples):
        raise ValueError("the output must keep one leading row per sample")
    results = tuple(
        SampleResult(
            equal=bits_equal(row, reference),
            differing_fraction=float((row != reference).double().mean()),
            relative_rms=_relative_rms(row, reference),
        )
        for row, reference in zip(batched.split(1), alone)
    )
    return BatchInvarianceReport(
        samples=results,
        operators=tuple(recorder.operators.values()),
        not_checked=tuple(recorder.unchecked),
        environment=_environment(batched.device),
    )
