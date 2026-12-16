"""torchrun --nproc-per-node <N> bench_rs.py: FSDP-sized reduce-scatter.

NCCL vs the fixed-tree all_to_all (vs the fixed-tree CUDA IPC when rl_engine._C is built).
Prints one JSON line on rank 0: ms per call."""

import json
import os
import time

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.inkling2_fsdp import (
    DeterministicReduceScatter,
    _ipc_available,
)

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
g = dist.group.WORLD
comms = {"all_to_all": DeterministicReduceScatter(mode="all_to_all")}
if _ipc_available():
    comms["ipc"] = DeterministicReduceScatter(mode="ipc")
for c in comms.values():
    c.prepare(g)
rows = []
for mib in (16, 110, 512, 1850):
    n = mib * 2**20 // 4 // world * world
    x = torch.randn(n, device="cuda")
    out = torch.empty(n // world, device="cuda")

    def nccl():
        dist.reduce_scatter_tensor(out, x, group=g)

    fns = {
        "nccl": nccl,
        **{k: (lambda c=c: c(out, x, g, dist.ReduceOp.SUM)) for k, c in comms.items()},
    }
    res = {"MiB": mib}
    for name, fn in fns.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        res[name + "_ms"] = round((time.perf_counter() - t) * 100, 2)
    torch.cuda.reset_peak_memory_stats()
    rows.append(res)
if rank == 0:
    print(json.dumps(rows))
dist.destroy_process_group()
