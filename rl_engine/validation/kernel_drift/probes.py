# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Records a job's operator calls and replays them on fixed data."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_CUDNN_FLAGS = ("benchmark", "deterministic", "allow_tf32")
_HASH_CHUNK = 1 << 22  # elements; keeps the hash's own memory at a few dozen MiB
_MASK64 = (1 << 64) - 1


def _kind(name: str) -> Optional[str]:
    """The probe kind of an ATen operator name, or None for operators that are not followed."""

    if "backward" in name:
        return None
    if "convolution" in name:
        return "conv"
    if "scaled_dot_product" in name:
        return "attention"
    return "group_norm" if "group_norm" in name else None


@dataclass(frozen=True)
class TensorSpec:
    """Everything about a tensor argument that can select a kernel; not its values."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: str

    @classmethod
    def of(cls, tensor: torch.Tensor) -> TensorSpec:
        return cls(tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, str(tensor.device))

    def fill(self, seed: int) -> torch.Tensor:
        """A tensor of this layout with values that depend on ``seed`` only."""

        base = [
            1 if step == 0 else size for size, step in zip(self.shape, self.stride, strict=True)
        ]
        out = torch.empty_strided(base, self.stride, dtype=self.dtype, device=self.device)
        if self.dtype.is_floating_point:
            generator = torch.Generator(self.device).manual_seed(seed)
            out.copy_(torch.randn(base, generator=generator, dtype=self.dtype, device=self.device))
        else:
            out.fill_(1)  # boolean masks: attend everywhere
        return out.expand(self.shape)


@dataclass(frozen=True)
class Probe:
    """One distinct operator call: the operator, its arguments and the cuDNN flags it ran under."""

    name: str
    kind: str
    op: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...]
    cudnn_flags: tuple[bool, ...]

    def tensors(self) -> list[Any]:
        """The arguments with every spec replaced by fixed data."""

        return [a.fill(i) if isinstance(a, TensorSpec) else a for i, a in enumerate(self.args)]

    def run(self, args: Sequence[Any]) -> torch.Tensor:
        """Call the operator as the job did and return its (first) output."""

        kwargs = {
            k: v.fill(len(self.args) + i) if isinstance(v, TensorSpec) else v
            for i, (k, v) in enumerate(self.kwargs)
        }
        device_type = next(a.device.type for a in args if isinstance(a, torch.Tensor))
        with torch.no_grad(), torch.autocast(device_type, enabled=False), _flags(self.cudnn_flags):
            out = self.op(*args, **kwargs)
        return out if isinstance(out, torch.Tensor) else out[0]


def _read_flags() -> tuple[bool, ...]:
    return tuple(bool(getattr(torch.backends.cudnn, name)) for name in _CUDNN_FLAGS)


@contextmanager
def _flags(values: tuple[bool, ...]) -> Iterator[None]:
    before = _read_flags()
    try:
        for name, value in zip(_CUDNN_FLAGS, values, strict=True):
            setattr(torch.backends.cudnn, name, value)
        yield
    finally:
        for name, value in zip(_CUDNN_FLAGS, before, strict=True):
            setattr(torch.backends.cudnn, name, value)


def _freeze(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return TensorSpec.of(value)
    return tuple(_freeze(v) for v in value) if isinstance(value, (list, tuple)) else value


class _Recorder(TorchDispatchMode):
    """Below autocast, so dtypes are the ones the kernel sees."""

    def __init__(self, kinds: frozenset[str]) -> None:
        super().__init__()
        self.kinds = kinds
        self.probes: dict[Any, Probe] = {}

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
    ) -> Any:
        kwargs = kwargs or {}
        kind = _kind(func._schema.name)
        if kind in self.kinds:
            self._add(kind, func, args, kwargs)
        return func(*args, **kwargs)

    def _add(self, kind: str, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        names = [a.name for a in func._schema.arguments]
        # Dropout draws random numbers; the kernel is what is under test.
        frozen = tuple(
            0.0 if name == "dropout_p" else _freeze(a) for name, a in zip(names, args, strict=False)
        )
        named = tuple(
            (k, 0.0 if k == "dropout_p" else _freeze(v)) for k, v in sorted(kwargs.items())
        )
        key = (func, frozen, named, _read_flags())
        if key not in self.probes:
            specs = [a for a in frozen if isinstance(a, TensorSpec)][:2]
            shapes = " ".join("x".join(map(str, s.shape)) for s in specs)
            dtype = str(specs[0].dtype).removeprefix("torch.") if specs else ""
            name = f"{len(self.probes)}:{kind} {shapes} {dtype}"
            self.probes[key] = Probe(name, kind, func, frozen, named, key[-1])


def record_probes(
    fn: Callable[[], Any], kinds: Sequence[str] = ("conv", "attention", "group_norm")
) -> tuple[Probe, ...]:
    """Run ``fn`` once and return its distinct convolution, attention and GroupNorm calls."""

    unknown = set(kinds) - {"conv", "attention", "group_norm"}
    if unknown:
        raise ValueError(f"unknown probe kinds {sorted(unknown)}")
    recorder = _Recorder(frozenset(kinds))
    with recorder:
        fn()
    return tuple(recorder.probes.values())


def _shift_xor(x: torch.Tensor, bits: int) -> torch.Tensor:
    return x ^ ((x >> bits) & ((1 << (64 - bits)) - 1))  # logical shift on int64


def _signed(value: int) -> int:
    return value - (1 << 64) if value >> 63 else value


def tensor_digest(tensor: torch.Tensor) -> str:
    """A 64-bit digest of dtype, shape and every bit, computed on the tensor's own device.

    Each element is mixed with its position (splitmix64) and the results are summed as integers, so
    the digest does not depend on the memory format or on the order of the sum.
    """

    integers = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    flat = tensor.detach().reshape(-1).view(integers[tensor.element_size()])
    total = 0
    for start in range(0, flat.numel(), _HASH_CHUNK):
        part = flat[start : start + _HASH_CHUNK].long()
        x = torch.arange(start + 1, start + 1 + part.numel(), device=flat.device)
        x = x * _signed(0x9E3779B97F4A7C15) ^ part
        x = _shift_xor(x, 30) * _signed(0xBF58476D1CE4E5B9)
        x = _shift_xor(x, 27) * _signed(0x94D049BB133111EB)
        total += int(_shift_xor(x, 31).sum())
    dtype = str(tensor.dtype).removeprefix("torch.")
    return f"{dtype}:{'x'.join(map(str, tensor.shape))}:{total & _MASK64:016x}"
