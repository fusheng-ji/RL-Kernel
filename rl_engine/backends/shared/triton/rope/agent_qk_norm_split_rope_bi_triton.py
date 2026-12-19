# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused QK-RMSNorm + split rotary embedding (forward and backward), batch-invariant.

Layout: q, k are [B, S, H, D] contiguous, so a norm row of N elements (N == D: one head,
N == H * D: one token) is N consecutive elements, and row r belongs to token r // HR with
HR = H * D // N rows per token.

Every row is computed by one program with a tile shape that depends only on the parameter set,
never on B or S, so the bits of q_out / k_out / grad_q / grad_k do not depend on the batch
composition, batch order or sequence splits. The sum of squares follows the pinned order of
PyTorch's CUDA RMSNorm (L lanes of 4-element vectors, sequential per lane, then folds by halves
within groups of 32 lanes, then (g0 + g2) + (g1 + g3)); every fold step is a single fp32
addition, implemented as a sum over an axis of size 2, which is exact and order free.
Weight gradients use per-program partials and a second, fixed-order reduction kernel:
no atomics, bitwise repeatable.
"""

import torch
import triton
import triton.language as tl

_NUM_SM = 148  # B200


@triton.jit
def _bf(v):
    """Round fp32 to bfloat16 (round to nearest even) and back."""
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _row_rstd(
    x_ptr,
    rbase,
    rmask,
    eps,
    INV_N: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BR: tl.constexpr,
):
    """rsqrt(sum(x^2) / N + eps) for BR rows, in the pinned summation order."""
    lane = tl.arange(0, L)
    t4 = tl.arange(0, 4)
    acc = tl.zeros((BR, L), dtype=tl.float32)
    lmask = rmask[:, None, None] & (lane < L)[None, :, None] & (t4 < 4)[None, None, :]
    for m in tl.static_range(M):
        # vector m * L + lane, elements 4 * vector + t
        col = (m * L + lane) * 4
        offs = rbase[:, None, None] + col[None, :, None] + t4[None, None, :]
        xv = tl.load(x_ptr + offs, mask=lmask, other=0.0).to(tl.float32)
        sq = tl.reshape(xv * xv, (BR, L, 2, 2))  # [.., t // 2, t % 2]
        ev, od = tl.split(sq)  # t in {0, 2}, t in {1, 3}
        s0, s2 = tl.split(ev)
        s1, s3 = tl.split(od)
        acc = acc + s0
        acc = acc + s1
        acc = acc + s2
        acc = acc + s3
    # within each group of 32 lanes: a[j] + a[j + 16], then by 8, 4, 2, 1
    a = tl.sum(tl.reshape(acc, (BR, G, 2, 16)), axis=2)
    a = tl.sum(tl.reshape(a, (BR, G, 2, 8)), axis=2)
    a = tl.sum(tl.reshape(a, (BR, G, 2, 4)), axis=2)
    a = tl.sum(tl.reshape(a, (BR, G, 2, 2)), axis=2)
    a = tl.sum(a, axis=2)  # [BR, G]
    if G == 4:
        a = tl.sum(tl.reshape(a, (BR, 2, 2)), axis=1)  # [g0 + g2, g1 + g3]
        tot = tl.sum(a, axis=1)
    else:
        tot = tl.sum(a, axis=1)
    # N is a power of two: multiplying by 1 / N is exactly the IEEE division
    return tl.rsqrt(tot * INV_N + eps)


@triton.jit
def _rows(
    blk,
    total_rows,
    S,
    N: tl.constexpr,
    HR: tl.constexpr,
    HPR: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
):
    """Row mask, int64 row base offset, and table base offset [BR, HPR] of a row block."""
    r = blk * BR + tl.arange(0, BR)
    rmask = r < total_rows
    rbase = r.to(tl.int64) * N
    s = (r // HR) % S
    hl = tl.arange(0, HPR)
    if T == 1:
        trow = s[:, None] + hl[None, :] * 0
    else:
        trow = s[:, None] * T + (r % HR)[:, None] * HPR + hl[None, :]
    return rmask, rbase, trow * R


@triton.jit
def _fwd_one(
    x_ptr,
    w_ptr,
    o_ptr,
    cos_ptr,
    sin_ptr,
    blk,
    total_rows,
    S,
    eps,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    HR: tl.constexpr,
    HPR: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BR: tl.constexpr,
    RP: tl.constexpr,
    TP: tl.constexpr,
    INV_N: tl.constexpr,
    ROUND_CROSS: tl.constexpr,
):
    rmask, rbase, tb = _rows(blk, total_rows, S, N, HR, HPR, T, R, BR)
    rstd = _row_rstd(x_ptr, rbase, rmask, eps, INV_N, L, M, G, BR)
    r3 = rstd[:, None, None]

    hl = tl.arange(0, HPR)
    ip = tl.arange(0, RP)
    jt = tl.arange(0, TP)
    hok = hl < HPR
    wm = hok[:, None] & (ip < R)[None, :]  # [HPR, RP]
    wmt = hok[:, None] & (jt < D - 2 * R)[None, :]  # [HPR, TP]
    col = hl[:, None] * D + ip[None, :]
    colt = hl[:, None] * D + 2 * R + jt[None, :]
    m3 = rmask[:, None, None] & wm[None, :, :]
    mt = rmask[:, None, None] & wmt[None, :, :]
    offs = rbase[:, None, None] + col[None, :, :]
    offt = rbase[:, None, None] + colt[None, :, :]
    toff = tb[:, :, None] + ip[None, None, :]

    c = _bf(tl.load(cos_ptr + toff, mask=m3, other=0.0))
    sn = _bf(tl.load(sin_ptr + toff, mask=m3, other=0.0))
    wl = tl.load(w_ptr + col, mask=wm, other=0.0).to(tl.float32)[None, :, :]
    wh = tl.load(w_ptr + col + R, mask=wm, other=0.0).to(tl.float32)[None, :, :]
    wt = tl.load(w_ptr + colt, mask=wmt, other=0.0).to(tl.float32)[None, :, :]
    xl = tl.load(x_ptr + offs, mask=m3, other=0.0).to(tl.float32)
    xh = tl.load(x_ptr + offs + R, mask=m3, other=0.0).to(tl.float32)
    xt = tl.load(x_ptr + offt, mask=mt, other=0.0).to(tl.float32)

    yl = _bf(wl * (r3 * xl))
    yh = _bf(wh * (r3 * xh))
    yt = wt * (r3 * xt)

    ac = _bf(yl * c)
    bc = _bf(yh * c)
    bs = yh * sn
    as_ = yl * sn
    if ROUND_CROSS:
        bs = _bf(bs)
        as_ = _bf(as_)
    ol = ac - bs
    oh = bc + as_

    tl.store(o_ptr + offs, ol.to(tl.bfloat16), mask=m3)
    tl.store(o_ptr + offs + R, oh.to(tl.bfloat16), mask=m3)
    tl.store(o_ptr + offt, yt.to(tl.bfloat16), mask=mt)


@triton.jit
def _fwd(
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    oq_ptr,
    ok_ptr,
    cos_ptr,
    sin_ptr,
    total_rows,
    S,
    eps,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    HR: tl.constexpr,
    HPR: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BR: tl.constexpr,
    RP: tl.constexpr,
    TP: tl.constexpr,
    INV_N: tl.constexpr,
    ROUND_CROSS: tl.constexpr,
):
    blk = tl.program_id(0)
    _fwd_one(
        q_ptr,
        wq_ptr,
        oq_ptr,
        cos_ptr,
        sin_ptr,
        blk,
        total_rows,
        S,
        eps,
        N,
        D,
        R,
        T,
        HR,
        HPR,
        L,
        M,
        G,
        BR,
        RP,
        TP,
        INV_N,
        ROUND_CROSS,
    )
    _fwd_one(
        k_ptr,
        wk_ptr,
        ok_ptr,
        cos_ptr,
        sin_ptr,
        blk,
        total_rows,
        S,
        eps,
        N,
        D,
        R,
        T,
        HR,
        HPR,
        L,
        M,
        G,
        BR,
        RP,
        TP,
        INV_N,
        ROUND_CROSS,
    )


@triton.jit
def _bwd_one(
    g_ptr,
    x_ptr,
    w_ptr,
    gx_ptr,
    part_ptr,
    cos_ptr,
    sin_ptr,
    pid,
    P,
    NB,
    total_rows,
    S,
    eps,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    HR: tl.constexpr,
    HPR: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BR: tl.constexpr,
    RP: tl.constexpr,
    TP: tl.constexpr,
    INV_N: tl.constexpr,
):
    hl = tl.arange(0, HPR)
    ip = tl.arange(0, RP)
    jt = tl.arange(0, TP)
    hok = hl < HPR
    wm = hok[:, None] & (ip < R)[None, :]  # [HPR, RP]
    wmt = hok[:, None] & (jt < D - 2 * R)[None, :]  # [HPR, TP]
    col = hl[:, None] * D + ip[None, :]
    colt = hl[:, None] * D + 2 * R + jt[None, :]
    wl = tl.load(w_ptr + col, mask=wm, other=0.0).to(tl.float32)[None, :, :]
    wh = tl.load(w_ptr + col + R, mask=wm, other=0.0).to(tl.float32)[None, :, :]
    wt = tl.load(w_ptr + colt, mask=wmt, other=0.0).to(tl.float32)[None, :, :]

    accl = tl.zeros((HPR, RP), dtype=tl.float32)
    acch = tl.zeros((HPR, RP), dtype=tl.float32)
    acct = tl.zeros((HPR, TP), dtype=tl.float32)

    for blk in range(pid, NB, P):
        rmask, rbase, tb = _rows(blk, total_rows, S, N, HR, HPR, T, R, BR)
        rstd = _row_rstd(x_ptr, rbase, rmask, eps, INV_N, L, M, G, BR)
        r3 = rstd[:, None, None]

        m3 = rmask[:, None, None] & wm[None, :, :]
        mt = rmask[:, None, None] & wmt[None, :, :]
        offs = rbase[:, None, None] + col[None, :, :]
        offt = rbase[:, None, None] + colt[None, :, :]
        toff = tb[:, :, None] + ip[None, None, :]

        c = _bf(tl.load(cos_ptr + toff, mask=m3, other=0.0))
        sn = _bf(tl.load(sin_ptr + toff, mask=m3, other=0.0))
        xl = tl.load(x_ptr + offs, mask=m3, other=0.0).to(tl.float32)
        xh = tl.load(x_ptr + offs + R, mask=m3, other=0.0).to(tl.float32)
        xt = tl.load(x_ptr + offt, mask=mt, other=0.0).to(tl.float32)
        gl = tl.load(g_ptr + offs, mask=m3, other=0.0).to(tl.float32)
        gh = tl.load(g_ptr + offs + R, mask=m3, other=0.0).to(tl.float32)
        gt = tl.load(g_ptr + offt, mask=mt, other=0.0).to(tl.float32)

        # transpose of the rotation
        dl = gl * c + gh * sn
        dh = gh * c - gl * sn
        dt = gt

        dot = tl.sum(tl.sum(wl * dl * xl, axis=2), axis=1)
        dot = dot + tl.sum(tl.sum(wh * dh * xh, axis=2), axis=1)
        dot = dot + tl.sum(tl.sum(wt * dt * xt, axis=2), axis=1)
        kk = (rstd * rstd * rstd * (dot * INV_N))[:, None, None]

        gxl = r3 * wl * dl - xl * kk
        gxh = r3 * wh * dh - xh * kk
        gxt = r3 * wt * dt - xt * kk
        tl.store(gx_ptr + offs, gxl.to(tl.bfloat16), mask=m3)
        tl.store(gx_ptr + offs + R, gxh.to(tl.bfloat16), mask=m3)
        tl.store(gx_ptr + offt, gxt.to(tl.bfloat16), mask=mt)

        # masked rows have x == 0 and finite rstd: they contribute exact zeros
        accl = accl + tl.sum(dl * xl * r3, axis=0)
        acch = acch + tl.sum(dh * xh * r3, axis=0)
        acct = acct + tl.sum(dt * xt * r3, axis=0)

    pbase = part_ptr + pid.to(tl.int64) * N
    tl.store(pbase + col, accl, mask=wm)
    tl.store(pbase + col + R, acch, mask=wm)
    tl.store(pbase + colt, acct, mask=wmt)


@triton.jit
def _bwd_x(
    gq_ptr,
    gk_ptr,
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    gxq_ptr,
    gxk_ptr,
    part_ptr,
    cos_ptr,
    sin_ptr,
    P,
    NB,
    total_rows,
    S,
    eps,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    HR: tl.constexpr,
    HPR: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BR: tl.constexpr,
    RP: tl.constexpr,
    TP: tl.constexpr,
    INV_N: tl.constexpr,
):
    pid = tl.program_id(0)
    _bwd_one(
        gq_ptr,
        q_ptr,
        wq_ptr,
        gxq_ptr,
        part_ptr,
        cos_ptr,
        sin_ptr,
        pid,
        P,
        NB,
        total_rows,
        S,
        eps,
        N,
        D,
        R,
        T,
        HR,
        HPR,
        L,
        M,
        G,
        BR,
        RP,
        TP,
        INV_N,
    )
    _bwd_one(
        gk_ptr,
        k_ptr,
        wk_ptr,
        gxk_ptr,
        part_ptr + P * N,
        cos_ptr,
        sin_ptr,
        pid,
        P,
        NB,
        total_rows,
        S,
        eps,
        N,
        D,
        R,
        T,
        HR,
        HPR,
        L,
        M,
        G,
        BR,
        RP,
        TP,
        INV_N,
    )


@triton.jit
def _bwd_w(
    part_ptr, dwq_ptr, dwk_ptr, P, N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr
):
    """Fixed-order sum of the per-program partials: [2, P, N] fp32 -> two [N] bf16."""
    pid = tl.program_id(0)
    which = tl.program_id(1)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    cmask = cols < N
    base = part_ptr + which.to(tl.int64) * P * N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        pr = p0 + tl.arange(0, BLOCK_P)
        tile = tl.load(
            base + pr.to(tl.int64)[:, None] * N + cols[None, :],
            mask=(pr[:, None] < P) & cmask[None, :],
            other=0.0,
        )
        acc = acc + tl.sum(tile, axis=0)
    out = acc.to(tl.bfloat16)
    if which == 0:
        tl.store(dwq_ptr + cols, out, mask=cmask)
    else:
        tl.store(dwk_ptr + cols, out, mask=cmask)


def _config(q, weight, cos):
    B, S, H, D = q.shape
    N = weight.shape[0]
    T, R = cos.shape[1], cos.shape[2]
    assert N % D == 0 and (H * D) % N == 0, "N must be D or H * D"
    assert 2 * R <= D and T in (1, H)
    L = min(128, N // 4)
    assert L in (32, 128) and N % (4 * L) == 0 and (N & (N - 1)) == 0  # 1 or 4 lane groups
    BR = max(1, 2048 // N)  # rows per tile: fixed per parameter set, independent of B and S
    TP = triton.next_power_of_2(D - 2 * R) if D > 2 * R else 1
    cfg = dict(
        N=N,
        D=D,
        R=R,
        T=T,
        HR=H * D // N,
        HPR=N // D,
        L=L,
        M=N // (4 * L),
        G=L // 32,
        BR=BR,
        RP=triton.next_power_of_2(R),
        TP=TP,
        INV_N=1.0 / N,
    )
    rows = B * S * H * D // N
    warps = 4 if N * BR <= 2048 else 8
    return cfg, rows, S, warps


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    cfg, rows, S, warps = _config(q, weight_q, cos)
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    if rows == 0:
        return q_out, k_out
    nb = triton.cdiv(rows, cfg["BR"])
    _fwd[(nb,)](
        q,
        k,
        weight_q,
        weight_k,
        q_out,
        k_out,
        cos,
        sin,
        rows,
        S,
        float(eps),
        ROUND_CROSS=bool(round_cross),
        num_warps=warps,
        enable_fp_fusion=False,
        **cfg,
    )
    return q_out, k_out


def backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    cfg, rows, S, warps = _config(q, weight_q, cos)
    N = cfg["N"]
    grad_q = torch.empty_like(q)
    grad_k = torch.empty_like(k)
    grad_wq = torch.empty_like(weight_q)
    grad_wk = torch.empty_like(weight_k)
    nb = triton.cdiv(rows, cfg["BR"])
    # programs of the row kernel; only the weight-gradient partial layout depends on it
    cap = min(8 * _NUM_SM, max(3 * _NUM_SM, (4 * _NUM_SM * 2048) // N))
    P = min(nb, cap)
    part = torch.empty((2, P, N), dtype=torch.float32, device=q.device)
    if P > 0:
        _bwd_x[(P,)](
            grad_q_out,
            grad_k_out,
            q,
            k,
            weight_q,
            weight_k,
            grad_q,
            grad_k,
            part,
            cos,
            sin,
            P,
            nb,
            rows,
            S,
            float(eps),
            num_warps=warps,
            enable_fp_fusion=False,
            **cfg,
        )
    BLOCK_N = 32
    _bwd_w[(triton.cdiv(N, BLOCK_N), 2)](
        part,
        grad_wq,
        grad_wk,
        P,
        N=N,
        BLOCK_N=BLOCK_N,
        BLOCK_P=64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return grad_q, grad_k, grad_wq, grad_wk
