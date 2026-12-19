# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hand-written fused Triton QK-RMSNorm + split RoPE (baseline arm of the kernel gate).

One program handles ``G`` norm rows of Q or K. The statistics replay the pinned reduction
order, every storage rounding of the eager expression is explicit, and the weight gradient
adds rows in order inside fixed 256-row tiles, then the tiles in order.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rstd(x, base, valid, eps, N: tl.constexpr, G: tl.constexpr, TREE: tl.constexpr):
    LANES: tl.constexpr = 128 if N >= 512 else N // 4
    ROUNDS: tl.constexpr = N // (4 * LANES)
    WARPS: tl.constexpr = LANES // 32
    lane = tl.arange(0, LANES)
    if TREE:
        acc = tl.zeros((G, LANES), dtype=tl.float32)
        for i in tl.static_range(ROUNDS):
            for e in tl.static_range(4):
                offset = base[:, None] + (i * LANES + lane[None, :]) * 4 + e
                value = tl.load(x + offset, mask=valid[:, None], other=0.0).to(tl.float32)
                acc = acc + value * value
        a16 = tl.sum(tl.reshape(acc, (G, WARPS, 2, 16)), axis=2)
        a8 = tl.sum(tl.reshape(a16, (G, WARPS, 2, 8)), axis=2)
        a4 = tl.sum(tl.reshape(a8, (G, WARPS, 2, 4)), axis=2)
        a2 = tl.sum(tl.reshape(a4, (G, WARPS, 2, 2)), axis=2)
        total = tl.sum(a2, axis=2)
        if WARPS == 4:
            total = tl.sum(tl.reshape(total, (G, 2, 2)), axis=1)
            mean = tl.sum(total, axis=1) / N
        else:
            mean = tl.reshape(total, (G,)) / N
    else:
        column = tl.arange(0, N)
        value = tl.load(x + base[:, None] + column[None, :], mask=valid[:, None], other=0.0)
        value = value.to(tl.float32)
        mean = tl.sum(value * value, axis=1) / N
    return tl.rsqrt(mean + eps)


@triton.jit
def _place(which, rows, G: tl.constexpr, N: tl.constexpr, D: tl.constexpr, seq, heads):
    """Norm rows of this program: element offsets, validity and table token."""
    row = (tl.program_id(0) // 2).to(tl.int64) * G + tl.arange(0, G)
    per_token = heads * D // N
    return row, row * N, row < rows, (row // per_token) % seq


def _forward(
    q, k, wq, wk, cos, sin, oq, ok, eps, rows, seq, heads,
    N: tl.constexpr, D: tl.constexpr, R: tl.constexpr, P: tl.constexpr, T: tl.constexpr,
    ROUND_CROSS: tl.constexpr, G: tl.constexpr, TREE: tl.constexpr,
):  # fmt: skip
    HN: tl.constexpr = N // D
    which = tl.program_id(0) % 2
    x = q if which == 0 else k
    w = wq if which == 0 else wk
    out = oq if which == 0 else ok
    dtype = x.dtype.element_ty
    row, base, valid, token = _place(which, rows, G, N, D, seq, heads)
    rstd = _rstd(x, base, valid, eps, N, G, TREE)[:, None, None]
    h = tl.arange(0, HN)[None, :, None]
    pair = tl.arange(0, P)[None, None, :]
    mask = valid[:, None, None] & (pair < R)
    inner = h * D + pair
    at = base[:, None, None] + inner
    low = tl.load(x + at, mask=mask, other=0.0).to(tl.float32)
    high = tl.load(x + at + R, mask=mask, other=0.0).to(tl.float32)
    wl = tl.load(w + inner, mask=pair < R, other=0.0).to(tl.float32)
    wh = tl.load(w + inner + R, mask=pair < R, other=0.0).to(tl.float32)
    low = (wl * (rstd * low)).to(dtype).to(tl.float32)
    high = (wh * (rstd * high)).to(dtype).to(tl.float32)
    table = (token[:, None, None] * T + (h if T > 1 else 0)) * R + pair
    c = tl.load(cos + table, mask=mask, other=0.0).to(dtype).to(tl.float32)
    s = tl.load(sin + table, mask=mask, other=0.0).to(dtype).to(tl.float32)
    cross_low, cross_high = high * s, low * s
    if ROUND_CROSS:
        cross_low = cross_low.to(dtype).to(tl.float32)
        cross_high = cross_high.to(dtype).to(tl.float32)
    out_low = (low * c).to(dtype).to(tl.float32) - cross_low
    out_high = (high * c).to(dtype).to(tl.float32) + cross_high
    tl.store(out + at, out_low.to(dtype), mask=mask)
    tl.store(out + at + R, out_high.to(dtype), mask=mask)
    if D > 2 * R:
        tail = 2 * R + tl.arange(0, D - 2 * R)[None, None, :]
        at = base[:, None, None] + h * D + tail
        value = tl.load(x + at, mask=valid[:, None, None], other=0.0).to(tl.float32)
        value = tl.load(w + h * D + tail).to(tl.float32) * (rstd * value)
        tl.store(out + at, value.to(dtype), mask=valid[:, None, None])


def _backward_x(
    gq, gk, q, k, wq, wk, cos, sin, dq, dk, rstd_out, eps, rows, seq, heads,
    N: tl.constexpr, D: tl.constexpr, R: tl.constexpr, P: tl.constexpr, T: tl.constexpr,
    G: tl.constexpr, TREE: tl.constexpr,
):  # fmt: skip
    HN: tl.constexpr = N // D
    which = tl.program_id(0) % 2
    g = gq if which == 0 else gk
    x = q if which == 0 else k
    w = wq if which == 0 else wk
    out = dq if which == 0 else dk
    dtype = x.dtype.element_ty
    row, base, valid, token = _place(which, rows, G, N, D, seq, heads)
    rstd = _rstd(x, base, valid, eps, N, G, TREE)
    tl.store(rstd_out + which * rows + row, rstd, mask=valid)
    h = tl.arange(0, HN)[None, :, None]
    pair = tl.arange(0, P)[None, None, :]
    mask = valid[:, None, None] & (pair < R)
    inner = h * D + pair
    at = base[:, None, None] + inner
    table = (token[:, None, None] * T + (h if T > 1 else 0)) * R + pair
    c = tl.load(cos + table, mask=mask, other=0.0).to(dtype).to(tl.float32)
    s = tl.load(sin + table, mask=mask, other=0.0).to(dtype).to(tl.float32)
    g_low = tl.load(g + at, mask=mask, other=0.0).to(tl.float32)
    g_high = tl.load(g + at + R, mask=mask, other=0.0).to(tl.float32)
    x_low = tl.load(x + at, mask=mask, other=0.0).to(tl.float32)
    x_high = tl.load(x + at + R, mask=mask, other=0.0).to(tl.float32)
    d_low = tl.load(w + inner, mask=pair < R, other=0.0).to(tl.float32) * (g_low * c + g_high * s)
    d_high = tl.load(w + inner + R, mask=pair < R, other=0.0).to(tl.float32)
    d_high = d_high * (g_high * c - g_low * s)
    dot = tl.sum(tl.sum(d_low * x_low + d_high * x_high, axis=2), axis=1)
    if D > 2 * R:
        tail = 2 * R + tl.arange(0, D - 2 * R)[None, None, :]
        at_tail = base[:, None, None] + h * D + tail
        valid_tail = valid[:, None, None]
        x_tail = tl.load(x + at_tail, mask=valid_tail, other=0.0).to(tl.float32)
        d_tail = tl.load(g + at_tail, mask=valid_tail, other=0.0).to(tl.float32)
        d_tail = tl.load(w + h * D + tail).to(tl.float32) * d_tail
        dot = dot + tl.sum(tl.sum(d_tail * x_tail, axis=2), axis=1)
    coef = (rstd * rstd * rstd * (dot / N))[:, None, None]
    r = rstd[:, None, None]
    tl.store(out + at, (r * d_low - x_low * coef).to(dtype), mask=mask)
    tl.store(out + at + R, (r * d_high - x_high * coef).to(dtype), mask=mask)
    if D > 2 * R:
        tl.store(out + at_tail, (r * d_tail - x_tail * coef).to(dtype), mask=valid_tail)


def _backward_w_tile(
    gq, gk, q, k, cos, sin, rstd_in, partial, rows, seq, heads, tiles,
    N: tl.constexpr, D: tl.constexpr, R: tl.constexpr, T: tl.constexpr, TILE: tl.constexpr,
):  # fmt: skip
    """``partial[which, tile, h]``: FP32 sum over one tile's rows, one head-wide column block."""
    HN: tl.constexpr = N // D
    pid = tl.program_id(0)
    which = pid % 2
    h = (pid // 2) % HN
    tile = (pid // (2 * HN)).to(tl.int64)
    g = gq if which == 0 else gk
    x = q if which == 0 else k
    dtype = x.dtype.element_ty
    per_token = heads * D // N
    column = tl.arange(0, D)
    is_low, is_high = column < R, (column >= R) & (column < 2 * R)
    rotary = column < 2 * R
    pair = tl.where(is_low, column, column - R)
    partner = tl.where(is_low, column + R, tl.where(is_high, column - R, column))
    sign = tl.where(is_low, 1.0, -1.0)
    acc = tl.zeros((D,), dtype=tl.float32)
    for row in range(tile * TILE, tl.minimum((tile + 1) * TILE, rows)):
        base = row * N + h * D
        token = (row // per_token) % seq
        table = (token * T + (h if T > 1 else 0)) * R + pair
        c = tl.load(cos + table, mask=rotary, other=1.0).to(dtype).to(tl.float32)
        s = tl.load(sin + table, mask=rotary, other=0.0).to(dtype).to(tl.float32)
        own = tl.load(g + base + column).to(tl.float32)
        other = tl.load(g + base + partner).to(tl.float32)
        d = own * c + sign * (other * s)
        acc += d * tl.load(x + base + column).to(tl.float32) * tl.load(rstd_in + which * rows + row)
    tl.store(partial + ((which * tiles + tile) * HN + h) * D + column, acc)


def _backward_w_fold(partial, dwq, dwk, tiles, HN: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    which, h = pid % 2, pid // 2
    out = dwq if which == 0 else dwk
    column = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    for tile in range(0, tiles):
        acc += tl.load(partial + ((which * tiles + tile) * HN + h) * D + column)
    tl.store(out + h * D + column, acc.to(out.dtype.element_ty))


forward_kernel = triton.jit(_forward)
backward_x_kernel = triton.jit(_backward_x)
backward_w_tile_kernel = triton.jit(_backward_w_tile)
backward_w_fold_kernel = triton.jit(_backward_w_fold)

TILE = 256


def _geometry(q, weight, cos):
    batch, seq, heads, dim = q.shape
    n, pairs = weight.shape[0], cos.shape[-1]
    constants = dict(N=n, D=dim, R=pairs, P=triton.next_power_of_2(pairs), T=cos.shape[1])
    return batch * seq * heads * dim // n, seq, heads, constants


def _config(n):
    return dict(G=8, num_warps=4) if n == 128 else dict(G=1, num_warps=8)


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    rows, seq, heads, constants = _geometry(q, weight_q, cos)
    config = _config(constants["N"])
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    grid = (2 * ((rows + config["G"] - 1) // config["G"]),)
    forward_kernel[grid](
        q, k, weight_q, weight_k, cos, sin, q_out, k_out, eps, rows, seq, heads,
        ROUND_CROSS=bool(round_cross), TREE=True, enable_fp_fusion=False, **constants, **config,
    )  # fmt: skip
    return q_out, k_out


def backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    rows, seq, heads, constants = _geometry(q, weight_q, cos)
    config = _config(constants["N"])
    grad_q, grad_k = torch.empty_like(q), torch.empty_like(k)
    dwq, dwk = torch.empty_like(weight_q), torch.empty_like(weight_k)
    rstd = torch.empty((2 * rows,), dtype=torch.float32, device=q.device)
    grid = (2 * ((rows + config["G"] - 1) // config["G"]),)
    backward_x_kernel[grid](
        grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, grad_q, grad_k, rstd,
        eps, rows, seq, heads, TREE=True, enable_fp_fusion=False, **constants, **config,
    )  # fmt: skip
    tiles = (rows + TILE - 1) // TILE
    n, dim = constants["N"], constants["D"]
    partial = torch.empty((2 * tiles * n,), dtype=torch.float32, device=q.device)
    constants.pop("P")
    backward_w_tile_kernel[(2 * (n // dim) * tiles,)](
        grad_q_out, grad_k_out, q, k, cos, sin, rstd, partial, rows, seq, heads, tiles,
        TILE=TILE, num_warps=2, enable_fp_fusion=False, **constants,
    )  # fmt: skip
    backward_w_fold_kernel[(2 * (n // dim),)](
        partial, dwq, dwk, tiles, HN=n // dim, D=dim, num_warps=2, enable_fp_fusion=False
    )
    return grad_q, grad_k, dwq, dwk
