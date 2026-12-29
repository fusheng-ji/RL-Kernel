# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Two and four CPU ranks: planted faults are found and named, healthy layouts are quiet."""

from __future__ import annotations

import json
import math
import socket
from datetime import timedelta
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from rl_engine.validation.parallel_gradients import capture_gradients, compare_gradients
from tests.validation.parallel_gradients.tiny_wan import (
    FAULTS,
    Layout,
    build,
    loss_of,
    reduce_like_the_loop,
    reported_norm,
)

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="needs gloo")
WORLDS = (2, 4)
HEALTHY = [
    (mode, dtype) for mode in ("ulysses", "ring", "module") for dtype in ("float64", "bfloat16")
]
WRAPS = ["ddp", "fsdp1-flat", "fsdp1-orig"] + ["fsdp2"] * hasattr(
    torch.distributed.fsdp, "fully_shard"
)


# gradient of the bias on the last rank; the other ranks have zeros, or none for None
LAST_RANK = {"nan": math.nan, "inf": math.inf, "extra": None, "both_zero": None}


def reference(dtype: torch.dtype, scale: float = 1.0):
    model = build(dtype)
    (scale * loss_of(model)).backward()
    return model


def wrap(model: nn.Module, how: str) -> nn.Module:
    """Shard every block, and what is left. One frozen layer, as in LoRA or partial training."""

    model.text.requires_grad_(False)
    if how == "ddp":
        return nn.parallel.DistributedDataParallel(model)
    if how == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (dist.get_world_size(),))
        for module in (*model.blocks, model):
            fully_shard(module, mesh=mesh)
        return model
    shard = partial(FSDP, device_id=torch.device("cpu"), use_orig_params=how == "fsdp1-orig")
    model.text = shard(model.text)  # one flat parameter cannot mix frozen and trained
    for i, block in enumerate(model.blocks):
        model.blocks[i] = shard(block)
    return shard(model)


def forward(wrapped: nn.Module, layout: Layout) -> torch.Tensor:
    """``loss_of`` through the wrapper's forward."""

    class Called:
        head = build().head

        def __call__(self, *args):
            return wrapped(*args)

    return loss_of(Called(), layout)  # type: ignore[arg-type]


def run_cases(rank: int, size: int, write) -> None:
    group = dist.group.WORLD
    whole = {name: capture_one(reference(getattr(torch, name))) for name in ("float64", "float32")}

    def compare(name, model, ref="float64", reduce=None, scale=1.0, **options):
        snap = capture_gradients(model, reduce=reduce)
        assert (snap is None) == (rank != 0)
        if snap is not None:
            grads = {k: scale * g for k, g in whole[ref].gradients.items()}
            if options.pop("frozen", False):
                grads = {k: g for k, g in grads.items() if not k.startswith("text.")}
            base = type(snap)(grads)
            write(name, compare_gradients(base, snap, axes={"sp": size}, **options).to_dict())

    def sequence_parallel(mode, fault=None, dtype=torch.float64):
        model, layout = build(dtype), Layout(mode, fault, group)
        loss_of(model, layout).backward()
        return model, layout

    for mode, dtype in HEALTHY:
        model, layout = sequence_parallel(mode, dtype=getattr(torch, dtype))
        reduce_like_the_loop(model, layout)
        ref = "float64" if dtype == "float64" else "float32"
        compare(f"healthy-{mode}-{dtype}", model, ref, reported_norm=reported_norm(model, layout))
    for fault, mode in FAULTS.items():
        if fault == "bf16_lookup":
            continue  # needs long sums: see the test with one process
        model, layout = sequence_parallel(mode, fault)
        reduce_like_the_loop(model, layout)
        compare(fault, model)
    model, layout = sequence_parallel("ulysses")
    compare("unreduced", model)
    compare("sum", model, reduce="sum")
    compare("mean", model, reduce="mean")
    reduce_like_the_loop(model, layout)
    compare("norm_twice", model, reported_norm=reported_norm(model, layout, meshes=2))

    for how in WRAPS:
        # Data parallel: rank r scales its loss by r + 1, and the wrapper averages.
        model = wrap(build(), how)
        ((rank + 1) * forward(model, Layout())).backward()
        compare(how, model, scale=(size + 1) / 2, frozen=True)
        # Sequence parallel under a wrapper that averages: the loss has to be scaled up.
        for name, factor in {"scaled": size, "unscaled": 1}.items():
            model = wrap(build(), how)
            (factor * forward(model, Layout(group=group))).backward()
            compare(f"{how}-sp-{name}", model, frozen=True)
        if how != "ddp":
            with pytest.raises(ValueError, match="leave reduce out"):
                capture_gradients(model, reduce="sum")

    # One gradient is wrong on the last rank only, and the snapshot is taken on the first.
    for case, value in LAST_RANK.items():
        model = nn.Linear(4, 4)
        model.weight.grad = torch.ones(4, 4)
        if case != "both_zero":
            model.bias.grad = None if value is None else torch.zeros(4)
        if rank == size - 1:
            model.bias.grad = torch.full((4,), 0.0 if value is None else value)
            if case == "extra":
                model.bias.grad += 1
        snap = capture_gradients(model)
        if snap is not None:
            base = type(snap)({"weight": torch.ones(4, 4)})
            write(f"last-{case}", compare_gradients(base, snap, axes={"dp": size}).to_dict())

    class Holder(nn.Module):  # a child that has the name DDP gives to what it wraps
        def __init__(self) -> None:
            super().__init__()
            self.module = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.module(x)

    for orig in (False, True):
        shard = partial(FSDP, device_id=torch.device("cpu"), use_orig_params=orig)
        model = shard(nn.Sequential(shard(Holder()), nn.Linear(4, 4)))
        model(torch.ones(2, 4)).sum().backward()
        snap = capture_gradients(model)
        if snap is not None:
            write(f"holder-{orig}", {"names": sorted(snap.gradients)})


def capture_one(model: nn.Module):
    """This process alone, although a process group exists."""

    from rl_engine.validation.parallel_gradients import GradientSnapshot

    return GradientSnapshot({n: p.grad for n, p in model.named_parameters()})


def worker(rank: int, size: int, port: int, folder: str) -> None:
    torch.set_num_threads(1)
    address = f"tcp://127.0.0.1:{port}"
    dist.init_process_group(
        "gloo", init_method=address, rank=rank, world_size=size, timeout=timedelta(seconds=60)
    )

    def write(name: str, report: dict) -> None:
        Path(folder, f"{name}-{size}.json").write_text(json.dumps(report))

    try:
        run_cases(rank, size, write)
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """Every case at both world sizes, in one set of processes per size."""

    folder = tmp_path_factory.mktemp("ranks")
    contexts = []
    for size in WORLDS:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        contexts.append(mp.spawn(worker, (size, port, str(folder)), nprocs=size, join=False))
    for context in contexts:
        while not context.join():
            pass

    def read(name: str, size: int) -> dict:
        return json.loads((folder / f"{name}-{size}.json").read_text())

    return read


@pytest.mark.parametrize("size", WORLDS)
@pytest.mark.parametrize("case", LAST_RANK)
def test_a_gradient_that_is_wrong_on_the_last_rank_only(case, size, report):
    found = [] if case == "both_zero" else [("ranks_differ", None, 1)]
    assert summary(report(f"last-{case}", size)) == found


def summary(report: dict) -> list[tuple]:
    return [(a["kind"], a["factor"], len(a["parameters"])) for a in report["alerts"]]


sizes = pytest.mark.parametrize("size", WORLDS)


@sizes
@pytest.mark.parametrize("mode, dtype", HEALTHY)
def test_healthy_layouts_are_quiet(mode, dtype, size, report):
    found = report(f"healthy-{mode}-{dtype}", size)
    assert found["alerts"] == [] and len(found["parameters"]) == 48
    worst = max(p["relative_error"] for p in found["parameters"])
    assert worst < (1e-12 if dtype == "float64" else 0.05)


def test_the_ring_direction_needs_more_than_two_ranks(report):
    assert report("ring_direction", 2)["alerts"] == []  # both directions meet the same neighbour
    ((kind, _, count),) = summary(report("ring_direction", 4))
    assert (kind, count) == ("wrong_direction", 32)


@sizes
@pytest.mark.parametrize("orig", [False, True])
def test_a_child_called_module_keeps_its_name(orig, size, report):
    names = ["0.module.bias", "0.module.weight", "1.bias", "1.weight"]
    assert report(f"holder-{orig}", size)["names"] == names


@sizes
def test_a_summing_gather_is_named_by_its_factor(size, report):
    assert summary(report("gather_sums_loss", size)) == [("wrong_factor", f"x{size} = sp", 38)]


@sizes
@pytest.mark.parametrize("fault", ["gather_drops_parts", "rope_offset"])
def test_lost_contributions_are_a_wrong_direction(fault, size, report):
    found = report(fault, size)
    assert "wrong_direction" in {a["kind"] for a in found["alerts"]}
    assert found["uniform_factor"] is None


@sizes
def test_a_norm_that_counts_the_ranks_twice(size, report):
    root = {2: "x1.41 = sqrt(sp)", 4: "x2 = sqrt(sp)"}[size]
    assert summary(report("norm_twice", size)) == [("wrong_norm", root, 0)]


@sizes
def test_parts_that_nobody_combined(size, report):
    assert "ranks_differ" in {kind for kind, _, _ in summary(report("unreduced", size))}
    assert report("sum", size)["alerts"] == []
    found = report("mean", size)
    assert summary(found) == [("wrong_factor", f"/{size} = sp", 48)]
    assert found["uniform_factor"] == pytest.approx(1 / size)


@sizes
@pytest.mark.parametrize("how", WRAPS)
def test_wrapped_models_give_whole_gradients(how, size, report):
    for name in (how, f"{how}-sp-scaled"):
        found = report(name, size)
        assert found["alerts"] == [] and len(found["parameters"]) == 46, name
    assert summary(report(f"{how}-sp-unscaled", size)) == [("wrong_factor", f"/{size} = sp", 46)]
