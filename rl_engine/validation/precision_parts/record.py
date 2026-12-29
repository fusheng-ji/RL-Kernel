# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record which values and dtypes the modules of a model really receive in one forward."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

# Path pieces that wrappers add: FSDP1, torch.compile, checkpointing, PEFT.
_WRAPPER_NAMES = {
    "_fsdp_wrapped_module",
    "_orig_mod",
    "_checkpoint_wrapped_module",
    "base_layer",
}
_WRAPPER_PREFIXES = ("base_model.model.", "module.")
# Ops that read only the shape of their tensor argument.
_SHAPE_ONLY = ("_like", "new_zeros", "new_ones", "new_full")
_ALLOCATES = {
    "empty",
    "empty_like",
    "empty_permuted",
    "empty_strided",
    "new_empty",
    "new_empty_strided",
}


@dataclass(frozen=True)
class Part:
    """One tensor as a module received or returned it."""

    order: int  # position in the forward
    module: str
    name: str  # "weight", "inv_freq", "rotary_emb[0]", "output[1]"
    kind: str  # "parameter", "buffer", "input" or "output"
    dtype: torch.dtype
    shape: tuple[int, ...]
    values: torch.Tensor  # CPU; the whole tensor, or a fixed random sample of a large one

    @property
    def key(self) -> str:
        return f"{self.module}.{self.name}" if self.module else self.name


@dataclass
class PartRecord:
    """The parts of one forward. ``compare_parts`` compares two of them."""

    parts: dict[str, Part] = field(default_factory=dict)

    def adapt(self, pattern: str, change: Callable[[torch.Tensor], torch.Tensor]) -> "PartRecord":
        """A copy with ``change`` applied to the parts whose key matches.

        For another implementation that lays the same table out differently, for example only
        every second column.
        """

        parts = dict(self.parts)
        for key, part in self.parts.items():
            if re.search(pattern, key):
                if part.values.numel() != math.prod(part.shape):
                    raise ValueError(f"{key} was sampled; record it with a larger max_elements")
                new = change(part.values.reshape(part.shape))
                parts[key] = dataclasses.replace(
                    part, shape=tuple(new.shape), values=new.reshape(-1).clone()
                )
        return PartRecord(parts)

    def save(self, path: str) -> None:
        torch.save([vars(p) for p in self.parts.values()], path)

    @classmethod
    def load(cls, path: str) -> "PartRecord":
        parts = [Part(**p) for p in torch.load(path, map_location="cpu", weights_only=True)]
        return cls({p.key: p for p in parts})


def plain_name(name: str) -> str:
    """Module name without what FSDP, torch.compile, checkpointing and PEFT add to it."""

    for prefix in _WRAPPER_PREFIXES:
        name = name.removeprefix(prefix)
    return ".".join(piece for piece in name.split(".") if piece not in _WRAPPER_NAMES)


def _tensors(value: Any, name: str, depth: int = 3) -> Iterator[tuple[str, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        yield name, value
    elif depth:
        if isinstance(value, Mapping):
            items = [(f"{name}[{k!r}]", v) for k, v in value.items()]
        elif isinstance(value, (list, tuple)):
            items = [(f"{name}[{i}]", v) for i, v in enumerate(value)]
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            items = [
                (f"{name}.{f.name}", getattr(value, f.name)) for f in dataclasses.fields(value)
            ]
        else:
            items = []
        for key, item in items:
            yield from _tensors(item, key, depth - 1)


def _inputs(module: torch.nn.Module, args: tuple, kwargs: dict) -> dict[str, torch.Tensor]:
    try:
        signature = inspect.signature(module.forward)
        named = dict(signature.bind(*args, **kwargs).arguments)
        for name, parameter in signature.parameters.items():
            if parameter.kind is parameter.VAR_KEYWORD:
                named.update(named.pop(name, {}))
    except (TypeError, ValueError):  # a forward that cannot be inspected
        named = {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
    return {n: t for key, value in named.items() for n, t in _tensors(value, key)}


def _sample(tensor: torch.Tensor, limit: int) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    if flat.numel() > limit:
        generator = torch.Generator().manual_seed(0)  # the same elements for the same size
        index = torch.randint(flat.numel(), (limit,), generator=generator)
        flat = flat[index.to(flat.device)]
    return flat.cpu().clone()


class _Storages:
    """A set of storages. A weak reference keeps the address of a freed one from being reused."""

    def __init__(self) -> None:
        self._refs: dict[int, StorageWeakRef] = {}

    def add(self, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()
        self._refs.setdefault(storage._cdata, StorageWeakRef(storage))

    def discard(self, tensor: torch.Tensor) -> None:
        self._refs.pop(tensor.untyped_storage()._cdata, None)

    def __contains__(self, tensor: torch.Tensor) -> bool:
        return tensor.untyped_storage()._cdata in self._refs


def _leaves(value: Any) -> list[torch.Tensor]:
    return [t for t in tree_leaves(value) if isinstance(t, torch.Tensor)]


class _Learned(TorchDispatchMode):
    """Finds every tensor computed from the weights or from the content inputs.

    Kept per storage, so views share it. ``blank`` holds memory that was allocated and that no
    PyTorch operator has filled yet. What such memory contains comes from a kernel that writes
    through a pointer, so its inputs are unknown and it is not taken for a fixed part.
    """

    def __init__(self) -> None:
        super().__init__()
        self.marked, self.blank = _Storages(), _Storages()

    def has(self, tensor: torch.Tensor) -> bool:
        return tensor in self.marked or tensor in self.blank

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func._schema.name.split("::")[-1]
        if name in _ALLOCATES:
            self.blank.add(out)
            return out
        if name.endswith(_SHAPE_ONLY):
            return out
        written = []  # in-place and out= arguments
        for i, argument in enumerate(func._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = args[i] if i < len(args) else kwargs.get(argument.name)
                written += _leaves(value)
        results = _leaves(out)
        same = {t.untyped_storage()._cdata for t in (*written, *results)}  # filled now, or a view
        used = _leaves((args, kwargs))
        learned = any(
            t in self.marked or (t in self.blank and t.untyped_storage()._cdata not in same)
            for t in used
        )
        for tensor in written:
            self.blank.discard(tensor)
        if learned:
            for tensor in (*written, *results):
                self.marked.add(tensor)
        return out


class _Recorder:
    def __init__(
        self,
        model: torch.nn.Module,
        content: Sequence[str],
        like: Optional[PartRecord],
        max_elements: int,
        weight_elements: int,
    ) -> None:
        self.record = PartRecord()
        self.like, self.content = like, tuple(content)
        self.limits = {"parameter": weight_elements}
        self.max_elements = max_elements
        self.learned = _Learned() if like is None else None
        # Of a wrapper and what it wraps, keep the inner one: named_modules yields it later.
        self.modules = {plain_name(n): m for n, m in model.named_modules()}
        self.wanted: Optional[dict[str, dict[str, set[str]]]] = None
        if like is not None:
            self.wanted = {}
            for part in like.parts.values():
                kinds = self.wanted.setdefault(part.module, {})
                kinds.setdefault(part.kind, set()).add(part.name)
        if self.learned is not None:
            for parameter in model.parameters():
                self.learned.marked.add(parameter)

    def _keep(self, module: str, name: str, kind: str, tensor: torch.Tensor) -> None:
        part = Part(
            len(self.record.parts),
            module,
            name,
            kind,
            tensor.dtype,
            tuple(tensor.shape),
            _sample(tensor, self.limits.get(kind, self.max_elements)),
        )
        self.record.parts.setdefault(part.key, part)  # the first call of a shared module

    def _is_fixed(self, module: str, name: str, kind: str, tensor: torch.Tensor) -> bool:
        if self.wanted is not None:
            return name in self.wanted.get(module, {}).get(kind, ())
        assert self.learned is not None
        return tensor.dtype != torch.bool and not self.learned.has(tensor)

    def _own_tensors(self, module: torch.nn.Module) -> Iterator[tuple[str, str, Any]]:
        if self.wanted is None:
            yield from (("parameter", n, t) for n, t in module._parameters.items())
            yield from (("buffer", n, t) for n, t in module._buffers.items())
            return
        # FSDP1 replaces parameters by plain attributes, so look the names up.
        for name, wrapped in self.modules.items():
            if wrapped is module:
                for kind in ("parameter", "buffer"):
                    for own in sorted(self.wanted.get(name, {}).get(kind, ())):
                        yield kind, own, getattr(module, own, None)

    def before(self, name: str, module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        inputs = _inputs(module, args, kwargs)
        if not name and self.learned is not None:
            for wanted in self.content:
                found = [t for n, t in inputs.items() if n.partition("[")[0] == wanted]
                if not found:
                    raise ValueError(
                        f"content input {wanted!r} is not a tensor argument of the forward; "
                        f"it has {sorted(inputs)}"
                    )
                for tensor in found:
                    self.learned.marked.add(tensor)
        for kind, own, tensor in self._own_tensors(module):
            if isinstance(tensor, torch.Tensor):
                if not tensor.is_floating_point() and not tensor.is_complex():
                    continue
                self._keep(name, own, kind, tensor)
        for key, tensor in inputs.items():
            if self._is_fixed(name, key, "input", tensor):
                self._keep(name, key, "input", tensor)

    def after(self, name: str, output: Any) -> None:
        for key, tensor in _tensors(output, "output"):
            if self._is_fixed(name, key, "output", tensor):
                self._keep(name, key, "output", tensor)

    @contextlib.contextmanager
    def attached(self) -> Iterator[PartRecord]:
        off = torch.utils._python_dispatch._disable_current_modes
        handles = []

        def add(name: str, module: torch.nn.Module) -> None:
            def pre(mod: torch.nn.Module, args: tuple, kwargs: dict) -> None:
                with off(), torch.no_grad():
                    self.before(name, mod, args, kwargs)

            def post(mod: torch.nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
                with off(), torch.no_grad():
                    self.after(name, output)

            handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(module.register_forward_hook(post, with_kwargs=True))

        try:
            for name, module in self.modules.items():
                if self.wanted is None or name in self.wanted:
                    add(name, module)
            with self.learned or contextlib.nullcontext():
                yield self.record
        finally:
            for handle in handles:
                handle.remove()


def record_parts(
    model: torch.nn.Module,
    *,
    content: Sequence[str] = (),
    like: Optional[PartRecord] = None,
    max_elements: int = 1 << 22,
    weight_elements: int = 4096,
) -> contextlib.AbstractContextManager[PartRecord]:
    """Record the parts of the forward that runs inside the ``with`` block.

    For the reference, pass ``content``: the names of the forward's arguments that carry the
    sample (latents, text features). Everything that depends neither on them nor on the weights
    is a fixed part. For the run to check, pass ``like=reference``: the same parts are recorded,
    without tracing, so the model may be wrapped or compiled.
    """

    if like is not None and content:
        raise ValueError("pass content for the reference, or like for the run to check, not both")
    return _Recorder(model, content, like, max_elements, weight_elements).attached()
