# SPDX-License-Identifier: Apache-2.0
"""K5: INK-56 O3 before/after on identical inputs (median ms, CUDA events).

"before" = the v1 kernels of commit 3e65c4ccc (one AttnRes call per query,
4096 lanes, FP32 output then ``rmsnorm_triton``); "after" = the O3 kernels
(multi-query, 2048 + 256 lanes, fused fixed-tree RMSNorm, BF16 output).
The v1 modules are extracted by ``run_ops.sh`` into ``<V1_DIR>``.

    python bench_o3.py <V1_DIR> 1,64,4096,16384 out.json
"""

from __future__ import annotations

import json
import sys

import torch
from triton.testing import do_bench

sys.path.insert(0, sys.argv[1])
import v1_attn_res as v1a  # noqa: E402
import v1_message_gates as v1m  # noqa: E402

from rl_engine.backends.shared.triton.inkling2 import (  # noqa: E402
    blend_cross_pass_message_triton,
    block_attention_residual_multi_triton,
)
from rl_engine.backends.shared.triton.norm.rmsnorm import rmsnorm_triton  # noqa: E402

H = 2304


def bench(fn) -> float:
    return float(do_bench(fn, warmup=25, rep=100, return_mode="median"))


def v1_norm(x, w):
    """The strict model's current norm after AttnRes / the controller."""
    return rmsnorm_triton(x.contiguous(), w.float().contiguous(), 1e-6).bfloat16()


def fwd_bwd(fn, leaves):
    def run():
        outs = fn()
        torch.autograd.grad(outs, leaves, [torch.ones_like(o) for o in outs])

    return run


def cases(tokens: int):
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*shape, dt=torch.float32, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dt)

    srcs = [r(tokens, H, dt=torch.bfloat16).requires_grad_(True) for _ in range(5)]
    add = r(tokens, H, dt=torch.bfloat16).requires_grad_(True)
    qs = [r(H).requires_grad_(True) for _ in range(4)]
    ws = [(1 + r(H, scale=0.1)).requires_grad_(True) for _ in range(4)]
    multi = block_attention_residual_multi_triton
    yield (
        "attn_res 1 query (5 src + addend)",
        lambda: [v1a.block_attention_residual_triton(srcs, qs[0], add)],
        lambda: multi(srcs, qs[:1], add),
        [*srcs, add, qs[0]],
    )
    yield (
        "attn_res.input x3 (full layer)",
        lambda: [v1a.block_attention_residual_triton(srcs, q, add) for q in qs[:3]],
        lambda: multi(srcs, qs[:3], add),
        [*srcs, add, *qs[:3]],
    )
    yield (
        "attn_res.message x4 (bank of 5)",
        lambda: [v1a.block_attention_residual_triton(srcs, q) for q in qs],
        lambda: multi(srcs, qs),
        [*srcs, *qs],
    )
    yield (
        "attn_res.input x3 + RMSNorm -> bf16",
        lambda: [
            v1_norm(v1a.block_attention_residual_triton(srcs, q, add), w)
            for q, w in zip(qs[:3], ws[:3], strict=True)
        ],
        lambda: multi(
            srcs, qs[:3], add, norm_weights=ws[:3], normalize=True, out_dtype=torch.bfloat16
        ),
        [*srcs, add, *qs[:3], *ws[:3]],
    )
    dest = r(tokens, H).requires_grad_(True)
    msg = r(tokens, H).requires_grad_(True)
    down = r(64, 2 * H, dt=torch.bfloat16, scale=0.02).requires_grad_(True)
    gain = r(H, 64, dt=torch.bfloat16, scale=0.1).requires_grad_(True)
    forget = r(H, 64, dt=torch.bfloat16, scale=0.1).requires_grad_(True)
    yield (
        "message gate + RMSNorm -> bf16",
        lambda: [
            v1_norm(v1m.blend_cross_pass_message_triton(dest, msg, down, gain, forget), ws[0])
        ],
        lambda: [
            blend_cross_pass_message_triton(
                dest, msg, down, gain, forget, norm_weight=ws[0], normalize=True
            )
        ],
        [dest, msg, down, gain, forget, ws[0]],
    )


def main() -> None:
    rows = []
    for tokens in [int(t) for t in sys.argv[2].split(",")]:
        for name, before, after, leaves in cases(tokens):
            with torch.no_grad():
                row = {
                    "op": name,
                    "tokens": tokens,
                    "before_fwd_ms": bench(before),
                    "after_fwd_ms": bench(after),
                }
            row["before_fwd_bwd_ms"] = bench(fwd_bwd(before, leaves))
            row["after_fwd_bwd_ms"] = bench(fwd_bwd(after, leaves))
            row["fwd_speedup"] = row["before_fwd_ms"] / row["after_fwd_ms"]
            row["fwd_bwd_speedup"] = row["before_fwd_bwd_ms"] / row["after_fwd_bwd_ms"]
            rows.append(row)
            print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    meta = {
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    with open(sys.argv[3], "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
