# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""UpdateCheck on sharded weights: two CPU ranks must report what one process reports."""

from __future__ import annotations

import json
import socket
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from rl_engine.validation.training_numerics import UpdateCheck, UpdateCheckConfig

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="needs gloo")
EVERY = UpdateCheckConfig(elements_per_group=1 << 40)
WRAPS = ["fsdp1-flat", "fsdp1-orig"] + ["fsdp2"] * hasattr(torch.distributed.fsdp, "fully_shard")
CASES = {
    f"{how}-{'lora' if lora else 'full'}-{str(dtype)[6:]}": (how, lora, dtype)
    for how in WRAPS
    for lora in (False, True)
    for dtype in (torch.bfloat16, torch.float32)
}


class Block(nn.Module):
    """LoRA on a frozen base, or a fully trained layer. The odd bias makes uneven shards."""

    def __init__(self, lora: bool):
        super().__init__()
        self.base = nn.Linear(33, 33)
        self.lora_A = nn.Linear(33, 5, bias=False) if lora else None
        self.lora_B = nn.Linear(5, 33, bias=False) if lora else None

    def forward(self, x):
        out = self.base(x)
        return x + out if self.lora_A is None else x + out + self.lora_B(self.lora_A(x))


def build(lora: bool, dtype: torch.dtype) -> nn.Module:
    torch.manual_seed(0)
    model = nn.ModuleDict({"blocks": nn.ModuleList(Block(lora) for _ in range(3))})
    for name, p in model.named_parameters():
        p.data = torch.randn(p.shape) * (0.0 if "lora_B" in name else 0.05)
        p.requires_grad_(not lora or "lora" in name)
    return model.to(dtype)


def train(model, blocks, dtype: torch.dtype, config=EVERY, **options) -> dict:
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=1e-5, eps=1e-12, **options)
    check = UpdateCheck(model.named_parameters(), optimizer, config)
    generator = torch.Generator().manual_seed(5)
    x, y = (torch.randn(64, 33, generator=generator).to(dtype) for _ in range(2))
    for _ in range(10):
        out = x
        for block in blocks:
            out = block(out)
        nn.functional.mse_loss(out, y).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert check.last_report is not None
    return check.last_report.to_dict()


def shard(model: nn.Module, how: str, lora: bool) -> nn.Module:
    blocks = model["blocks"]
    if how == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (2,))
        for block in blocks:
            fully_shard(block, mesh=mesh)
        return model
    options = dict(device_id=torch.device("cpu"), use_orig_params=how == "fsdp1-orig")
    for i, block in enumerate(blocks):
        if how == "fsdp1-flat" and lora:  # one flat parameter cannot mix frozen and trained
            block.lora_A, block.lora_B = FSDP(block.lora_A, **options), FSDP(
                block.lora_B, **options
            )
        else:
            blocks[i] = FSDP(block, **options)
    return model


def worker(rank: int, port: int, folder: str) -> None:
    torch.set_num_threads(1)
    address = f"tcp://127.0.0.1:{port}"
    dist.init_process_group(
        "gloo", init_method=address, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for name, (how, lora, dtype) in CASES.items():
            model = shard(build(lora, dtype), how, lora)
            report = train(model, model["blocks"], dtype)
            Path(folder, f"{name}-{rank}.json").write_text(json.dumps(report))
        params = dict(build(False, torch.float32).named_parameters())
        if rank == 1:
            params.pop("blocks.2.base.bias")
        with pytest.raises(ValueError, match="train different parameters"):
            UpdateCheck(params.items(), torch.optim.AdamW(params.values()))
        Path(folder, f"refused-{rank}").touch()
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def two_ranks(tmp_path_factory) -> Path:
    """Every sharded case in one pair of processes."""

    folder = tmp_path_factory.mktemp("two-ranks")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker, args=(port, str(folder)), nprocs=2, join=True)
    return folder


@pytest.mark.parametrize("name", [n for n in CASES if not n.endswith("float32")])
def test_two_ranks_report_what_one_process_reports(name, two_ranks):
    first, second = (json.loads((two_ranks / f"{name}-{r}.json").read_text()) for r in range(2))
    assert first == second
    model = build(CASES[name][1], torch.bfloat16)
    single = train(model, model["blocks"], torch.bfloat16)
    assert [a["group"] for a in first["alerts"]] == [a["group"] for a in single["alerts"]]
    assert first["alerts"] and {a["kind"] for a in first["alerts"]} == {"update_lost"}
    for ours, reference in zip(first["groups"], single["groups"], strict=True):
        for key in ("group", "param_dtype", "tensors", "sampled_elements"):
            assert ours[key] == reference[key], key
        for key in ("kept_share", "kept_share_total", "changed_share_total", "eps_limited_share"):
            assert ours[key] == pytest.approx(reference[key], abs=0.02), key


@pytest.mark.parametrize("name", [n for n in CASES if n.endswith("float32")])
def test_fp32_shards_are_quiet(name, two_ranks):
    assert json.loads((two_ranks / f"{name}-0.json").read_text())["alerts"] == []


def test_ranks_with_different_parameters_are_refused(two_ranks):
    assert (two_ranks / "refused-0").exists() and (two_ranks / "refused-1").exists()
