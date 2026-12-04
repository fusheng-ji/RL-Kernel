# SPDX-License-Identifier: Apache-2.0
"""Informational: do other tile shapes give the pinned config's bits on this GPU?

On B200 every probed shape agreed (BF16 MMA accumulates K sequentially).
Whether SM90 (wgmma) behaves the same is what this records.  Not a gate: the
library always launches the pinned configuration.

Usage: tile_probe.py OUT.jsonl
"""

from __future__ import annotations

import json
import sys

import torch
from triton.tools.tensor_descriptor import TensorDescriptor

from rl_engine.backends.shared.triton.moe import inkling2_moe as k
from rl_engine.models.inkling2 import moe_triton as moe

E, D, F, T = 128, 2304, 1152, 1024


def main() -> int:
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn(T, D, generator=gen) * 0.5).bfloat16().cuda()
    w = (torch.randn(E, 2 * F, D, generator=gen) * 0.03).bfloat16().cuda()
    ids = torch.rand(T, E, generator=gen).topk(8, dim=-1).indices.cuda()
    plan = moe.plan_routes(ids, E)
    xs = x.index_select(0, plan.row_token)
    pinned = k.grouped_gemm(xs, w, plan.schedule, plan.num_rows)
    native = torch._grouped_mm(xs, w.transpose(1, 2), offs=plan.expert_offsets[1:])
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    sm100 = k._is_sm100(x.device)
    rows = [{"probe": "torch._grouped_mm", "bitwise_vs_pinned": bool(torch.equal(native, pinned))}]
    for block_n, block_k, warps, stages in (
        (128, 64, 4, 4),
        (128, 64, 8, 3),
        (256, 32, 8, 3),
        (128, 128, 8, 3),
        (64, 64, 4, 4),
    ):
        out = torch.empty_like(pinned)
        try:
            x_desc = TensorDescriptor.from_tensor(xs, [k.BLOCK_M, block_k])
            k._grouped_gemm_kernel[(sms,)](
                x_desc,
                x_desc,
                x_desc,
                out,
                TensorDescriptor.from_tensor(w, [1, block_n, block_k]),
                out,
                plan.schedule,
                (plan.schedule.numel() - 1) // 3,
                plan.num_rows,
                w.shape[1],
                w.shape[2],
                out.stride(0),
                DENSE=False,
                HAS_ROW_IDX=False,
                B_NK=True,
                SPLIT_A=False,
                WARP_SPEC=sm100,
                NUM_SMS=sms,
                BLOCK_M=k.BLOCK_M,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                GROUP_M=k.GROUP_M,
                num_warps=warps,
                num_stages=stages,
            )
            torch.cuda.synchronize()
            row = {"bitwise_vs_pinned": bool(torch.equal(out, pinned))}
        except Exception as exc:  # resource limits are a result here
            row = {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"}
        rows.append({"probe": f"bn{block_n}-bk{block_k}-w{warps}-s{stages}", **row})
    with open(sys.argv[1], "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
