# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Full gradients of a plain, DDP, FSDP1 or FSDP2 model, by original parameter name."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, Union

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # torch < 2.5
    from torch.distributed._tensor import DTensor  # type: ignore[no-redef]

_WRAPPERS = re.compile(
    r"(?:^|(?<=\.))(?:_fsdp_wrapped_module|_checkpoint_wrapped_module|_orig_mod)\.|^module\."
    r"|^base_model\.model\."
)


def clean_name(name: str) -> str:
    """The parameter's name without FSDP, checkpoint, compile, DDP and peft wrappers."""

    while (shorter := _WRAPPERS.sub("", name)) != name:
        name = shorter
    return name


@dataclass
class GradientSnapshot:
    """Full gradients on the CPU. ``rank_spread`` says how far the ranks' copies are apart."""

    gradients: dict[str, torch.Tensor]
    rank_spread: dict[str, float] = field(default_factory=dict)

    def save(self, path: Union[str, "os.PathLike[str]"]) -> None:
        torch.save({"gradients": self.gradients, "rank_spread": self.rank_spread}, path)

    @classmethod
    def load(cls, path: Union[str, "os.PathLike[str]"]) -> "GradientSnapshot":
        return cls(**torch.load(path, map_location="cpu", weights_only=True, mmap=True))


@torch.no_grad()
def capture_gradients(
    model: torch.nn.Module,
    *,
    process_group: Optional[dist.ProcessGroup] = None,
    reduce: Optional[str] = None,
) -> Optional[GradientSnapshot]:
    """The gradients ``model`` holds now, whole and on the CPU.

    Call it after ``backward`` and before clipping or ``optimizer.step``. With ``torch.distributed``
    it is collective over ``process_group`` (default: all ranks); the group's first rank gets the
    snapshot, the others None.

    ``reduce`` is for a bare parallel model without a training loop, whose ranks each hold a part of
    the gradient: "sum" or "mean" combines them first. Leave it out when DDP or the loop has already
    done so; FSDP models refuse it.
    """

    if reduce not in (None, "sum", "mean"):
        raise ValueError(f'reduce must be None, "sum" or "mean", got {reduce!r}')
    distributed = dist.is_available() and dist.is_initialized()
    size = dist.get_world_size(process_group) if distributed else 1
    first = not distributed or dist.get_rank(process_group) == 0
    snapshot = GradientSnapshot({})
    for name, param, grad, whole in _gradients(model):
        if name in snapshot.rank_spread:
            raise ValueError(f"two parameters are called {name}")
        if whole and reduce is not None:
            raise ValueError("FSDP has already combined the gradients: leave reduce out")
        spread = 0.0
        if size > 1 and not whole:
            present = torch.tensor(float(grad is not None), device=_device(model))
            dist.all_reduce(present, group=process_group)
            if 0 < present.item() < size and reduce is None:
                spread = float("inf")  # some ranks have no gradient at all
            elif present.item() > 0:
                if grad is None:
                    grad = torch.zeros_like(param)
                if reduce is not None:
                    grad = grad.detach().clone(memory_format=torch.contiguous_format)
                    dist.all_reduce(grad, group=process_group)
                    if reduce == "mean":
                        grad /= size
                else:
                    spread = _spread(grad, process_group)
        snapshot.rank_spread[name] = spread
        if first and grad is not None:
            snapshot.gradients[name] = grad.detach().cpu().clone()
    return snapshot if first else None


def _device(model: torch.nn.Module) -> torch.device:
    if dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return next(model.parameters()).device


def _spread(grad: torch.Tensor, group: Optional[dist.ProcessGroup]) -> float:
    """Largest distance of a rank's copy to the first rank's, relative to the latter."""

    first = grad.detach().clone(memory_format=torch.contiguous_format)
    dist.broadcast(first, dist.get_global_rank(group, 0) if group else 0, group=group)
    norms = torch.stack([(grad - first).double().norm(), first.double().norm()])
    dist.all_reduce(norms, dist.ReduceOp.MAX, group=group)
    distance, scale = norms.tolist()
    return distance / scale if scale > 0 else (float("inf") if distance > 0 else 0.0)


_Entry = tuple[str, torch.Tensor, Optional[torch.Tensor], bool]


def _gradients(model: torch.nn.Module) -> Iterator[_Entry]:
    """``(name, parameter, gradient, already the same whole tensor on every rank)`` of every
    parameter that is trained, in the same order on every rank."""

    flat = {
        id(module._handle.flat_param): module._handle
        for module in model.modules()
        if isinstance(module, FSDP) and getattr(module, "_has_params", False)
    }
    if flat:
        yield from _fsdp1_gradients(model, flat)
        return
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        grad = param.grad
        if isinstance(param, DTensor):
            yield clean_name(name), param, None if grad is None else grad.full_tensor(), True
        else:
            yield clean_name(name), param, grad, False


def _fsdp1_gradients(model: torch.nn.Module, handles: dict[int, Any]) -> Iterator[_Entry]:
    """FSDP1 keeps one flat gradient shard per unit; gather it and cut it into parameters."""

    prefix = {
        id(module._handle): clean_name(f"{name}." if name else "")
        for name, module in model.named_modules()
        if isinstance(module, FSDP) and getattr(module, "_has_params", False)
    }
    for handle in handles.values():
        flat = handle.flat_param
        if not flat.requires_grad:
            continue
        # With use_orig_params the shard is held by the original parameters.
        shard = handle.sharded_grad
        size = dist.get_world_size(handle.process_group)
        device = handle.device
        present = torch.tensor(float(shard is not None), device=device)
        dist.all_reduce(present, group=handle.process_group)
        full = None
        if present.item() > 0:
            local = flat._local_shard if shard is None else shard
            own = torch.zeros_like(local) if shard is None else shard.contiguous()
            full = own.new_empty(size * own.numel(), device=device)
            dist.all_gather_into_tensor(full, own.to(device), group=handle.process_group)
            full = full[: flat._unpadded_unsharded_size.numel()]
        views = iter(() if full is None else handle._get_unflat_views(full))
        for fqn in flat._fqns:
            yield prefix[id(handle)] + clean_name(fqn), flat, next(views, None), True
