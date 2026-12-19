# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 row-host LoRA under DP attention: an attention host (sharded over the attention-TP
group) reduces over that group, never over the whole TP group, whose other ranks hold the rows
of other DP groups."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams


def _coord(world: int, name: str):
    return types.SimpleNamespace(world_size=world, rank_in_group=0, device_group=name)


@pytest.fixture
def groups(monkeypatch):
    """TP32 with attention DP4: attention-TP 8 (the full-checkpoint cell's rollout)."""
    tp, attn = _coord(32, "tp"), _coord(8, "attn")
    dist = types.ModuleType("sglang.srt.distributed")
    ps = types.ModuleType("sglang.srt.distributed.parallel_state")
    dist.get_tp_group = ps.get_tp_group = lambda: tp
    ps.get_attn_tp_group = lambda: attn
    dist.parallel_state = ps
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed", dist)
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", ps)
    used: list[str] = []

    def reduce(t, group):
        used.append(group)
        return t

    monkeypatch.setattr(sm, "tp_tree_all_reduce", reduce)
    monkeypatch.setattr(full_seams, "_dense_lora_rows", lambda *a: [])
    return used


def _run(tp_size: int, mode: str):
    host = types.SimpleNamespace(input_is_parallel=True, tp_size=tp_size, _rlk_row_mode=mode)
    base = torch.ones(3, 4, dtype=torch.bfloat16)
    z = torch.zeros(1, 4, 2)
    return full_seams.strict_forward_with_base(
        None, host, base, lambda: base, z, z, [0, 4], reduce=True
    )


@pytest.mark.parametrize("mode", [full_seams.ROW_REDUCE_FIRST, full_seams.ROW_PER_RANK])
@pytest.mark.parametrize("tp_size, expected", [(8, ["attn"]), (32, ["tp"]), (1, [])])
def test_row_host_reduces_over_its_own_group(groups, mode, tp_size, expected):
    _run(tp_size, mode)
    assert groups == expected


@pytest.mark.parametrize("mode", [full_seams.ROW_REDUCE_FIRST, full_seams.ROW_PER_RANK])
def test_unknown_shard_count_is_refused(groups, mode):
    with pytest.raises(RuntimeError, match="neither the TP group"):
        _run(16, mode)
    assert groups == []
