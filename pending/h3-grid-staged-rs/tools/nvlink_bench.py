"""NVLink transports at the 768p H3 sizes (torchrun, one node, 4 ranks): remote-load pull against
remote-store push of the FP32 reduce-scatter chunk, the current staged reduce-scatter of one O/down
linear (scatter_units), and the all-gather of the BF16 input shard over the deterministic collective,
NCCL and symmetric-memory push / pull. Times are per call, all ranks running at once."""
import json
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.extension import _C
from rl_engine.distributed.algorithms.collectives import DeterministicCollective

ROWS, H = 37728, 5376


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
    return s.elapsed_time(e) / n


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    share = -(-ROWS // world)
    coll = DeterministicCollective(device=dev, max_size_bytes=256 << 20)
    per_chunk = coll.max_size_bytes // (world * H * 4)
    step = -(-share // -(-share // per_chunk))
    out = {"world": world, "share_rows": share, "chunk_rows": step}
    gb = lambda nbytes, ms: round(nbytes / ms / 1e6, 1)  # noqa: E731

    # FP32 reduce-scatter chunk: block r of every rank goes to rank r
    buf = symm.empty((world, step, H), dtype=torch.float32, device=dev)
    hdl = symm.rendezvous(buf, group.group_name)
    peers = [hdl.get_buffer(r, (world, step, H), torch.float32) for r in range(world)]
    src = torch.randn(world, step, H, device=dev)
    tmp = torch.empty(world, step, H, device=dev)
    others = [r for r in range(world) if r != rank]
    moved = len(others) * step * H * 4

    def pull():
        for r in others:
            tmp[r].copy_(peers[r][rank])

    def push():
        for r in others:
            peers[r][rank].copy_(src[r])

    def local_tree():  # the reduce a push needs afterwards: four local slots, fixed tree
        return (buf[0] + buf[1]) + (buf[2] + buf[3]) if world == 4 else buf.sum(0)

    for name, fn in (("rs_chunk_pull_copy", pull), ("rs_chunk_push_copy", push)):
        ms = timed(fn)
        out[name] = {"ms": round(ms, 3), "GBps_remote": gb(moved, ms)}
    out["rs_chunk_local_tree"] = {"ms": round(timed(local_tree), 3)}

    # the current staged reduce-scatter of one O/down linear (2 units, TP4) and its pieces
    parts = [[torch.randn(ROWS, H, device=dev)] for _ in range(2)]
    ms = timed(lambda: par.scatter_units(coll, parts))
    out["rs_linear_scatter_units"] = {"ms": round(ms, 3), "GBps_remote": gb(3 * share * H * 4, ms)}
    flat = [p[0] for p in parts]
    staged = torch.empty(world * step, H, device=dev)

    def blocks_only():
        for first in range(0, share, step):
            count = min(step, share - first)
            _C.h3_fp32_unit_sum_blocks(
                flat, 2, staged[: world * count], world, count, first, share, ROWS
            )

    out["rs_linear_unit_sum_blocks_only"] = {"ms": round(timed(blocks_only), 3)}
    ms = timed(lambda: coll.reduce_scatter(staged[: world * step].contiguous()))
    out["rs_chunk_deterministic"] = {"ms": round(ms, 3), "GBps_remote": gb(moved, ms)}

    # BF16 all-gather of the input shard (an exact copy: any transport gives the same bytes)
    shard = torch.randn(share, H, device=dev).bfloat16()
    gathered = torch.empty(world * share, H, device=dev, dtype=torch.bfloat16)
    ag_moved = len(others) * share * H * 2
    ms = timed(lambda: coll.all_gather(shard))
    out["ag_deterministic"] = {"ms": round(ms, 3), "GBps_remote": gb(ag_moved, ms)}
    ms = timed(lambda: dist.all_gather_into_tensor(gathered, shard))
    out["ag_nccl"] = {"ms": round(ms, 3), "GBps_remote": gb(ag_moved, ms)}
    agb = symm.empty((world, share, H), dtype=torch.bfloat16, device=dev)
    ahdl = symm.rendezvous(agb, group.group_name)
    apeers = [ahdl.get_buffer(r, (world, share, H), torch.bfloat16) for r in range(world)]

    def ag_push():  # my shard straight into every peer's output slot
        for r in others:
            apeers[r][rank].copy_(shard)

    def ag_pull():  # every peer's staged shard into my output
        for r in others:
            gathered[r * share : (r + 1) * share].copy_(apeers[r][r])

    for name, fn in (("ag_symm_push", ag_push), ("ag_symm_pull", ag_pull)):
        ms = timed(fn)
        out[name] = {"ms": round(ms, 3), "GBps_remote": gb(ag_moved, ms)}
    coll.close()
    if rank == 0:
        print(json.dumps(out))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
