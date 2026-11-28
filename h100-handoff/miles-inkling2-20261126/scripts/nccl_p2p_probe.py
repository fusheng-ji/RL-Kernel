#!/usr/bin/env python3
"""Round-4 NCCL probe: the H2 trainer's first NCCL P2P use, without miles.

Run by torchrun, 2 nodes x 4 GPUs. H2 b and b3 hung in the first MoE token-count exchange
(all_to_all of 8x16 int64, then a host read), while NCCL set up its P2P connections lazily;
the collectives before it (rings, trees) worked.
Phases, in order (each prints one line on rank 0, a hang stops at the phase it is in):
  coll    all_reduce + all_gather_into_tensor (ring/tree connections, like seq <= 880 in H2)
  a2a     all_to_all_single 8x16 int64, then .tolist() (the H2 seq-881 op and its host read)
  sendrecv  batch_isend_irecv between rank r and r+4 mod 8 (one cross-node pair each,
            like the pipeline rows)
  a2a_big all_to_all_single 32 MiB bf16 per rank
"""
import datetime
import os
import sys
import time

import torch
import torch.distributed as dist

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(dev)
t0 = time.time()


def say(msg):
    if rank == 0:
        print(f"[{time.time() - t0:7.1f}s] {os.environ.get('VARIANT', '?')} {msg}", flush=True)


timeout = datetime.timedelta(seconds=int(os.environ.get("PROBE_TIMEOUT", "120")))
dist.init_process_group("nccl", device_id=dev, timeout=timeout)
say(f"init ok world={world}")

x = torch.full((1024,), float(rank), device=dev)
dist.all_reduce(x)
g = torch.empty(world * 1024, device=dev)
dist.all_gather_into_tensor(g, x)
torch.cuda.synchronize()
say(f"coll ok sum={x[0].item():.0f}")

cnt = torch.arange(world * 16, device=dev, dtype=torch.int64) + 1000 * rank
out = torch.empty_like(cnt)
dist.all_to_all_single(out, cnt)
vals = out.tolist()
assert vals[16 * ((rank + 1) % world)] == 1000 * ((rank + 1) % world) + 16 * rank, "a2a content"
say("a2a ok")

peer = (rank + world // 2) % world
s = torch.full((1 << 20,), float(rank), device=dev)
r = torch.empty_like(s)
for w in dist.batch_isend_irecv([dist.P2POp(dist.isend, s, peer), dist.P2POp(dist.irecv, r, peer)]):
    w.wait()
torch.cuda.synchronize()
assert r[0].item() == float(peer), "sendrecv content"
say("sendrecv ok")

big = torch.full((world, 2 << 20), float(rank), device=dev, dtype=torch.bfloat16)
bo = torch.empty_like(big)
dist.all_to_all_single(bo, big)
torch.cuda.synchronize()
assert bo[:, 0].float().tolist() == [float(i) for i in range(world)], "a2a_big content"
say("a2a_big ok")

dist.barrier()
dist.destroy_process_group()
say("PASS")
sys.exit(0)
