# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Which elements the update check follows, for plain, FSDP1 and FSDP2 models."""

from __future__ import annotations

import bisect
import itertools
import re
import zlib
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import torch

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # torch < 2.5
    from torch.distributed._tensor import DTensor  # type: ignore[no-redef]

SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)
FLAT_PARAM = "_flat_param"
_WRAPPERS = re.compile(
    r"(?:^|(?<=\.))(?:_fsdp_wrapped_module|_checkpoint_wrapped_module|_orig_mod)\.|^module\."
    r"|^base_model\.model\."
)
_LORA = re.compile(r"\blora_(?:embedding_)?(A|B|down|up)\b")


@dataclass(frozen=True)
class Shard:
    """This rank's elements of one parameter: ``numel`` of them from ``offset`` in the flat local
    data of ``param``, the tensor the optimizer steps."""

    name: str
    param: torch.Tensor
    offset: int
    numel: int


def local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def clean_name(name: str) -> str:
    """The parameter's name without FSDP, checkpoint, compile, DDP and peft wrappers."""

    while (shorter := _WRAPPERS.sub("", name)) != name:
        name = shorter
    return name


def _flat_shards(name: str, param: torch.Tensor) -> list[Shard]:
    """The original parameters inside an FSDP1 flat parameter (``use_orig_params=False``)."""

    fqns = getattr(param, "_fqns", None)
    infos = getattr(param, "_shard_param_infos", None)
    if fqns is None or infos is None or len(fqns) != len(infos):
        raise RuntimeError(
            f"{name}: this torch version keeps FSDP1 shard metadata elsewhere; "
            "use use_orig_params=True or FSDP2"
        )
    unit = name[: -len(FLAT_PARAM)]
    return [
        Shard(clean_name(unit + fqn), param, info.offset_in_shard or 0, info.numel_in_shard or 0)
        for fqn, info in zip(fqns, infos)
    ]


def optimizer_shards(
    named_parameters: Iterable[tuple[str, torch.Tensor]], optimizer: torch.optim.Optimizer
) -> list[Shard]:
    """Every parameter ``optimizer`` steps, by original name. Raises on what it cannot follow."""

    waiting = {id(p) for group in optimizer.param_groups for p in group["params"]}
    shards: list[Shard] = []
    for name, param in named_parameters:
        if id(param) not in waiting:
            continue
        waiting.remove(id(param))  # a tied parameter counts once
        if param.dtype not in SUPPORTED_DTYPES:
            raise TypeError(f"{name}: only BF16 and FP32 weights are supported, got {param.dtype}")
        if getattr(param, "_is_flat_param", False):
            shards.extend(_flat_shards(name, param))
            continue
        if isinstance(param, DTensor):
            if any(p.is_partial() for p in param.placements):
                raise TypeError(f"{name}: a partial DTensor holds no weight values")
        elif type(param) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError(f"{name}: tensor subclass {type(param).__name__} is not supported")
        shards.append(Shard(clean_name(name), param, 0, local(param).numel()))
    if waiting:
        raise ValueError(
            f"{len(waiting)} tensors of the optimizer are not in named_parameters. Build the "
            "optimizer after wrapping the model; if it steps separate master weights, pass those "
            "tensors with their names"
        )
    if not shards:
        raise ValueError("the optimizer has no parameters")
    return shards


def _place(name: str) -> tuple[str, Optional[int], str]:
    """``(stack, layer index, "/lora_A" | "/lora_B" | "")`` of a cleaned parameter name."""

    lora = _LORA.search(name)
    role = "" if lora is None else "/lora_A" if lora[1] in ("A", "down") else "/lora_B"
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part.isdigit() and i > 0:
            return ".".join(parts[:i]), int(part), role
    return "other", None, role


def default_groups(names: Iterable[str], layer_ranges: int) -> Callable[[str], str]:
    """Split every stack of numbered layers into ``layer_ranges`` runs, LoRA A apart from B.

    A and B must not share a group: B starts at zero and keeps almost any update, A does not, and a
    joint norm would hide that.
    """

    layers: dict[str, set[int]] = {}
    for name in names:
        stack, index, _ = _place(name)
        if index is not None:
            layers.setdefault(stack, set()).add(index)
    span: dict[tuple[str, int], str] = {}
    for stack, found in layers.items():
        order = sorted(found)
        runs = layer_ranges if len(order) >= layer_ranges else 1
        for r in range(runs):
            run = order[r * len(order) // runs : (r + 1) * len(order) // runs]
            label = f"{stack}.{run[0]}" + (f"-{run[-1]}" if len(run) > 1 else "")
            span.update({(stack, i): label for i in run})

    def group(name: str) -> str:
        stack, index, role = _place(name)
        return (stack if index is None else span[(stack, index)]) + role

    return group


def pick_by_size(sizes: list[int], count: int, seed: int) -> list[tuple[int, float]]:
    """Up to ``count`` parameters, each with the number of elements of the group it stands for.

    A parameter with more than one place's share of the elements is always taken and stands for
    itself. The others are drawn with a chance in proportion to their size and stand for those not
    drawn, so that weighted sums are unbiased. They are drawn in random order: at a fixed spacing, a
    stack of equal layers can give the same parameter of every layer."""

    left, chosen = list(range(len(sizes))), {}
    places = count
    while len(left) > places:
        total = sum(sizes[i] for i in left)
        large = {i for i in left if sizes[i] * places >= total}
        if not large:
            break
        chosen.update({i: float(sizes[i]) for i in large})
        left = [i for i in left if i not in large]
        places -= len(large)
    if len(left) <= places:
        chosen.update({i: float(sizes[i]) for i in left})
        return sorted(chosen.items())
    generator = torch.Generator().manual_seed(seed)
    order = [left[i] for i in torch.randperm(len(left), generator=generator).tolist()]
    ends = list(itertools.accumulate(sizes[i] for i in order))
    stride = ends[-1] / places
    start = float(torch.rand((), generator=generator, dtype=torch.float64))
    for k in range(places):
        i = min(bisect.bisect_right(ends, (start + k) * stride), len(order) - 1)
        chosen[order[i]] = stride
    return sorted(chosen.items())


def sample_positions(shard: Shard, total: int, elements: int, seed: int) -> Optional[torch.Tensor]:
    """Spread positions in this rank's part of a parameter of ``total`` elements, about ``elements``
    over all ranks. None means every element. Uses its own generator, never the global one."""

    if total <= elements or shard.numel == 0:
        return None
    count = -(-shard.numel * elements // total)
    generator = torch.Generator().manual_seed(seed ^ zlib.crc32(shard.name.encode()))
    jitter = torch.rand(count, generator=generator, dtype=torch.float64)
    spread = (torch.arange(count, dtype=torch.float64) + jitter) * (shard.numel / count)
    return spread.long().clamp_(max=shard.numel - 1)
