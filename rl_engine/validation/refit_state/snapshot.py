# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record every tensor and flag that is reachable from an engine's model and caches."""

from __future__ import annotations

import gc
import hashlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterator, Mapping, Optional

import torch
from torch import nn

from rl_engine.validation.refit_state.schema import StateSnapshot, TensorRecord

# Wrappers that rename a tensor without changing it: LoRA layers (PEFT, vLLM) and torch.compile.
_WRAPPERS = ("base_layer", "_orig_mod")
_MAX_DEPTH = 8  # of nested containers
_MAX_FLAG = 200  # characters; a longer value is replaced by its digest
# Attributes that every module has. ``training`` is the only one of them that is a switch.
_COMMON = frozenset(vars(nn.Module())) - {"training"}


def canonical_name(name: str) -> str:
    """``name`` without the path segments that wrappers add."""

    return ".".join(part for part in name.split(".") if part not in _WRAPPERS)


def tensor_record(tensor: torch.Tensor) -> TensorRecord:
    """Two records are equal exactly when dtype, shape and every byte are."""

    local = tensor.detach()
    if hasattr(local, "to_local"):  # DTensor: this rank's shard
        local = local.to_local()
    dtype, shape = str(local.dtype).replace("torch.", ""), tuple(local.shape)
    digest = hashlib.sha256(f"{dtype}{shape}".encode())
    if local.is_meta:
        digest.update(b"meta")  # no bytes: never equal to a tensor that has some
    elif local.numel():
        flat = local.resolve_conj().resolve_neg().cpu().contiguous().reshape(-1)
        digest.update(flat.view(torch.uint8).numpy())
    return TensorRecord(dtype, shape, local.numel() * local.element_size(), digest.hexdigest())


def _is_flag(value: Any, depth: int = 0) -> bool:
    """None, a bool, a number, or a list, tuple or mapping of them. Text is not: it holds paths."""

    if value is None or type(value) in (bool, int, float):
        return True
    if depth < _MAX_DEPTH and isinstance(value, Mapping):
        return all(isinstance(k, (str, int)) and _is_flag(v, depth + 1) for k, v in value.items())
    return (
        depth < _MAX_DEPTH
        and isinstance(value, (list, tuple))
        and all(_is_flag(v, depth + 1) for v in value)
    )


def _flag_record(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_FLAG else hashlib.sha256(text.encode()).hexdigest()


def _in_value(value: Any, name: str, depth: int = 0) -> Iterator[tuple[str, Any]]:
    """Tensors and flags in ``value`` and in containers below it. Other objects are not opened."""

    if isinstance(value, torch.Tensor) or _is_flag(value):
        yield name, value
    elif depth < _MAX_DEPTH and isinstance(value, Mapping):
        for i, (key, item) in enumerate(value.items()):
            # A key that is not text may hold a memory address: use its position.
            yield from _in_value(item, f"{name}.{key if isinstance(key, str) else i}", depth + 1)
    elif depth < _MAX_DEPTH and isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _in_value(item, f"{name}.{i}", depth + 1)


def _in_module(root: nn.Module, prefix: str) -> Iterator[tuple[str, Any]]:
    """Parameters, buffers (also non-persistent ones), and tensors and flags in plain attributes."""

    for path, module in root.named_modules():
        base = f"{prefix}.{path}" if path else prefix
        for attribute, value in vars(module).items():
            if attribute in ("_parameters", "_buffers"):
                yield from ((f"{base}.{k}", t) for k, t in value.items() if t is not None)
            elif attribute not in _COMMON:
                yield from _in_value(value, f"{base}.{attribute}")


def _storage(tensor: torch.Tensor) -> tuple[str, int, int]:
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr(), storage.nbytes()


def _count_uncovered(covered: list[torch.Tensor]) -> tuple[int, int]:
    plain = [t.to_local() if hasattr(t, "to_local") else t for t in covered]
    known = {_storage(t) for t in plain if not t.is_meta}
    devices = {device for device, _, _ in known}
    others = set()
    for obj in gc.get_objects():
        # type() and not isinstance: lazy proxies import their target when asked for __class__.
        if type(obj) in (torch.Tensor, nn.Parameter) and str(obj.device) in devices:
            others.add(_storage(obj))
    others -= known
    return len(others), sum(nbytes for _, _, nbytes in others)


@torch.no_grad()
def snapshot_state(
    roots: Mapping[str, Any],
    *,
    source: str = "rank0",
    outputs: Optional[Mapping[str, torch.Tensor]] = None,
    rename: Callable[[str], str] = canonical_name,
    count_uncovered: bool = False,
    workers: int = 8,
) -> StateSnapshot:
    """Record the state of this process. Reads only.

    ``roots`` maps a name to a module, a tensor, a flag or a container of them. Pass each cache as
    its own root, for example ``{"model": model, "prompt_cache": cache.entries}``: objects other
    than modules, mappings, lists and tuples are not opened. ``count_uncovered`` reports how much
    the roots leave out.

    ``source`` names the process; use the same names on both engines. ``outputs`` are the probe's
    results if this process has them. ``rename`` makes the tensor names of both engines
    comparable; flags keep their full name, because a wrapper has flags of its own.
    """

    found: dict[str, torch.Tensor] = {}
    flags: dict[str, str] = {}
    for root_name, root in roots.items():
        walk = _in_module if isinstance(root, nn.Module) else _in_value
        for name, value in walk(root, root_name):
            if not isinstance(value, torch.Tensor):
                flags[name] = _flag_record(value)
                continue
            name = rename(name)
            if found.setdefault(name, value) is not value:
                raise ValueError(f"two tensors are named {name!r}; pass another `rename`")
    uncovered = _count_uncovered(list(found.values())) if count_uncovered else (None, None)
    with ThreadPoolExecutor(max_workers=workers) as pool:  # hashing releases the GIL
        records = dict(zip(found, pool.map(tensor_record, found.values())))
    return StateSnapshot(
        source=source,
        tensors=records,
        outputs={name: tensor_record(t) for name, t in (outputs or {}).items()},
        flags=flags,
        uncovered_tensors=uncovered[0],
        uncovered_bytes=uncovered[1],
    )


__all__ = ["canonical_name", "snapshot_state", "tensor_record"]
