"""Can the FP32 reduce-scatter of one row chunk run under the O / down GEMM of the next chunk?
(torchrun, one node, 4 ranks, the 768p chunk: 2358 rows of every rank's share = 9432 rows.)
GEMM alone, reduce-scatter alone (SM pull kernel), copy-engine pulls alone (all_gather_many), and
each transfer on a side stream while the GEMM runs on the main stream."""
import json
import os

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
from rl_engine.distributed.algorithms.collectives import DeterministicCollective

H = 5376


def timed(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    dist.barrier()
    return round(s.elapsed_time(e) / n, 3)


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=dev)
    coll = DeterministicCollective(device=dev, max_size_bytes=256 << 20)
    rows = 2358 * world
    out = {"world": world, "gemm_backend": bg.backend()}
    side = torch.cuda.Stream()
    staged = torch.randn(rows, H, device=dev)
    rs_out = torch.empty(rows // world, H, device=dev)
    ce_in = torch.randn(rows // world, H, device=dev)  # a quarter: all_gather_many moves 3 of them in
    for name, k in (("o", 7168 // 8), ("down", 14336 // 8)):  # one canonical unit of K
        x = torch.randn(rows, k, device=dev).bfloat16()
        w = torch.randn(H, k, device=dev).bfloat16()

        def gemm():
            return bg.gemm(x, w, b_t=True, out_dtype=torch.float32)

        def rs():
            coll.reduce_scatter(staged, out=rs_out)

        def ce():
            coll.all_gather_many((ce_in,))

        def both(transfer, reps=2):  # the two units of a TP4 rank under one transfer
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                transfer()
            for _ in range(reps):
                gemm()
            main.wait_stream(side)

        out[name] = {
            "gemm_unit": timed(gemm),
            "rs_chunk": timed(rs),
            "ce_pull_chunk": timed(ce),
            "two_gemm_units": timed(lambda: (gemm(), gemm())),
            "two_units_with_rs": timed(lambda: both(rs)),
            "two_units_with_ce": timed(lambda: both(ce)),
        }
    coll.close()
    if rank == 0:
        print(json.dumps(out))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
