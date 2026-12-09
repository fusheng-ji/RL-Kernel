"""Staged reduce-scatter (scatter_units) against the materialized one (sp_scatter of unit_sum),
bitwise, at the 768p rollout shape, on the rollout's own collective size.
torchrun, 1 node, N ranks.

Variants, each ITERS times:
  plain   scatter_units vs sp_scatter(unit_sum) on random FP32 units
  gemm    the same on the units of the real O / down GEMMs (par._unit_parts)
  lora    gemm, then the z all-reduce of the LoRA row forward (by_columns), as _RowParallelLoRA
  sync    plain with a device sync + barrier around every reserve / unit-sum / reduce (race check)
One JSON line per rank and variant: mismatching elements, max |diff|, first (row, col), the chunk
of that row, whether repeats agree with each other.
"""

import json
import os

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3.ws2_comm import by_columns, sp_scatter
from rl_engine.distributed.algorithms.collectives import DeterministicCollective

ROWS = int(os.environ.get("ROWS", 37727))
H = 5376
ITERS = int(os.environ.get("ITERS", 8))


def chunk_step(coll, rows, columns):
    share = -(-rows // coll.world_size)
    per_chunk = coll.max_size_bytes // (coll.world_size * columns * 4)
    return share, -(-share // -(-share // per_chunk))


def compare(name, ref, got, step, repeats):
    diff = ref.view(torch.int32) != got.view(torch.int32)
    bad = int(diff.sum())
    res = {
        "variant": name,
        "rank": dist.get_rank(),
        "mismatch": bad,
        "elements": ref.numel(),
        "repeats_agree": all(
            torch.equal(r.view(torch.int32), got.view(torch.int32)) for r in repeats
        ),
    }
    if bad:
        idx = diff.nonzero()[0].tolist()
        res.update(
            first=idx,
            chunk=idx[0] // step,
            max_abs=float((ref - got).abs().nan_to_num(float("inf")).max()),
            bad_rows=int(diff.any(1).sum()),
        )
    return res


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=dev)
    world, rank = dist.get_world_size(), dist.get_rank()
    coll = DeterministicCollective(device=dev, max_size_bytes=par.GRID_COLLECTIVE_BYTES)
    share, step = chunk_step(coll, ROWS, H)
    if rank == 0:
        print(
            json.dumps(
                {
                    "world": world,
                    "rows": ROWS,
                    "share": share,
                    "chunk_rows": step,
                    "capacity": coll.max_size_bytes,
                    "gpu": torch.cuda.get_device_name(),
                    "staged": par._stages(coll),
                }
            ),
            flush=True,
        )
    g = torch.Generator(device=dev).manual_seed(1234 + rank)
    unit = {"o": 7168 // par.UNITS, "down": 14336 // par.UNITS}

    def random_units():
        return [[torch.randn(ROWS, H, device=dev, generator=g)] for _ in range(par.UNITS // world)]

    def gemm_units(kind):
        k = unit[kind] * (par.UNITS // world)
        x = (torch.randn(ROWS, k, device=dev, generator=g) * 0.5).bfloat16()
        w = (torch.randn(H, k, device=dev, generator=g) * 0.02).bfloat16()
        return par._unit_parts(x, w, world)

    sync_coll = coll
    real_reserve, real_rs = coll.reserve_staging, coll.reduce_scatter_reserved

    def fence():
        torch.cuda.synchronize()
        dist.barrier()

    for variant in ("plain", "gemm", "lora", "sync"):
        if variant == "sync":

            def reserve(*a, **k):
                fence()
                t = real_reserve(*a, **k)
                fence()
                return t

            def rs(*a, **k):
                fence()
                t = real_rs(*a, **k)
                fence()
                return t

            sync_coll.reserve_staging, sync_coll.reduce_scatter_reserved = reserve, rs
        worst = None
        for it in range(ITERS):
            units = (
                random_units()
                if variant in ("plain", "sync")
                else gemm_units("o" if it % 2 == 0 else "down")
            )
            ref = sp_scatter(coll, par.unit_sum(units)).clone()
            outs = []
            for _ in range(2):
                outs.append(par.scatter_units(coll, units).clone())
                if variant == "lora":
                    z = torch.randn(ROWS, 64 * 3, device=dev, generator=g)
                    by_columns(coll, z, coll.all_reduce)
            torch.cuda.synchronize()
            res = compare(variant, ref, outs[-1], step, outs[:-1])
            res["iter"] = it
            if worst is None or res["mismatch"] > worst["mismatch"] or not res["repeats_agree"]:
                worst = res
            if res["mismatch"] or not res["repeats_agree"]:
                print(json.dumps(res), flush=True)
        print(json.dumps({"summary": variant, **worst}), flush=True)
    coll.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
