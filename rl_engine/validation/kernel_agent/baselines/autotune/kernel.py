# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton-autotune baseline arm: the fused kernels with an ordinary ``tl.sum`` statistic.

Triton picks the row grouping and the warp count by timing. The reduction order is Triton's,
not the pinned one, so this arm is timed for comparison and makes no bitwise claim.
"""

import torch
import triton

from rl_engine.validation.kernel_agent.baselines.handwritten import kernel as hand


def _tuned(fn):
    configs = [triton.Config({"G": g}, num_warps=w) for g in (1, 2, 4, 8, 16) for w in (1, 2, 4, 8)]

    def small_enough(configs, named_args, **kwargs):
        n = named_args.get("N", kwargs.get("N"))
        return [c for c in configs if 128 <= c.kwargs["G"] * n <= 8192]

    return triton.autotune(configs, key=["N", "D", "rows"], prune_configs_by={
        "early_config_prune": small_enough
    })(triton.jit(fn))  # fmt: skip


forward_kernel = _tuned(hand._forward)
backward_x_kernel = _tuned(hand._backward_x)


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    rows, seq, heads, constants = hand._geometry(q, weight_q, cos)
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    forward_kernel[lambda meta: (2 * ((rows + meta["G"] - 1) // meta["G"]),)](
        q, k, weight_q, weight_k, cos, sin, q_out, k_out, eps, rows, seq, heads,
        ROUND_CROSS=bool(round_cross), TREE=False, **constants,
    )  # fmt: skip
    return q_out, k_out


def backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    rows, seq, heads, constants = hand._geometry(q, weight_q, cos)
    grad_q, grad_k = torch.empty_like(q), torch.empty_like(k)
    dwq, dwk = torch.empty_like(weight_q), torch.empty_like(weight_k)
    rstd = torch.empty((2 * rows,), dtype=torch.float32, device=q.device)
    backward_x_kernel[lambda meta: (2 * ((rows + meta["G"] - 1) // meta["G"]),)](
        grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, grad_q, grad_k, rstd,
        eps, rows, seq, heads, TREE=False, **constants,
    )  # fmt: skip
    tiles = (rows + hand.TILE - 1) // hand.TILE
    n, dim = constants["N"], constants["D"]
    partial = torch.empty((2 * tiles * n,), dtype=torch.float32, device=q.device)
    constants.pop("P")
    hand.backward_w_tile_kernel[(2 * (n // dim) * tiles,)](
        grad_q_out, grad_k_out, q, k, cos, sin, rstd, partial, rows, seq, heads, tiles,
        TILE=hand.TILE, num_warps=2, **constants,
    )  # fmt: skip
    hand.backward_w_fold_kernel[(2 * (n // dim),)](
        partial, dwq, dwk, tiles, HN=n // dim, D=dim, num_warps=2
    )
    return grad_q, grad_k, dwq, dwk
