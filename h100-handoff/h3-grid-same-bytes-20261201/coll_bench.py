"""Time the deterministic collective at the H3 grid sizes (torchrun, one node)."""

import json
import os

import torch
import torch.distributed as dist

from rl_engine.distributed import create_deterministic_collective


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    dev = torch.device("cuda")
    out = {}
    with create_deterministic_collective(
        group=dist.group.WORLD, device=dev, max_size_bytes=256 << 20
    ) as c:
        cases = {
            "ar_f32_2148x5376": lambda x: c.all_reduce(x),
            "rs_ag_f32_2148x5376": lambda x: c.all_gather(c.reduce_scatter(x)),
            "rs_f32_2148x5376": lambda x: c.reduce_scatter(x),
            "ag_bf16_537x5376": None,
            "ar_f32_4296x5376": lambda x: c.all_reduce(x),
            "rs_ag_f32_4296x5376": lambda x: c.all_gather(c.reduce_scatter(x)),
            "ar_f32_2148x64": lambda x: c.all_reduce(x),
        }
        for name, fn in cases.items():
            rows, cols = (int(v) for v in name.rsplit("_", 1)[1].split("x"))
            dt = torch.bfloat16 if "bf16" in name else torch.float32
            x = torch.randn(rows, cols, device=dev).to(dt)
            if fn is None:
                fn = c.all_gather
            for _ in range(5):
                fn(x)
            torch.cuda.synchronize()
            dist.barrier()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            n = 50
            s.record()
            for _ in range(n):
                fn(x)
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / n
            out[name] = {
                "ms": round(ms, 4),
                "GBps_tensor": round(x.numel() * x.element_size() / ms / 1e6, 1),
            }
    if rank == 0:
        print(json.dumps({"world": world, **out}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
