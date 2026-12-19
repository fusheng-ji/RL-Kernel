# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU fixture candidate with the pinned arithmetic. It exists to test the gate, not for speed."""

import torch

from rl_engine.validation.kernel_agent.hostkernel import host_kernel


def halves(acc):
    while acc.shape[-1] > 1:
        acc = acc.unflatten(-1, (2, -1))
        acc = acc[..., 0, :] + acc[..., 1, :]
    return acc[..., 0]


def tree(terms):
    n = terms.shape[-1]
    lanes = min(128, n // 4)
    x = terms.unflatten(-1, (n // (4 * lanes), lanes, 4))
    acc = torch.zeros_like(x[..., 0, :, 0])
    for i in range(x.shape[-3]):
        for e in range(4):
            acc = acc + x[..., i, :, e]
    return halves(halves(acc.unflatten(-1, (lanes // 32, 32))))


def norm_rows(x, n):
    return x.flatten(-2).unflatten(-1, (-1, n)).float()


@host_kernel
def fused_forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    dtype, r = q.dtype, cos.shape[-1]
    c, s = cos.to(dtype).float()[None], sin.to(dtype).float()[None]
    out = []
    for x, w in ((q, weight_q), (k, weight_k)):
        rows = norm_rows(x, w.shape[0])
        rstd = torch.rsqrt(tree(rows * rows) / w.shape[0] + eps)[..., None]
        y = (w.float() * (rstd * rows)).to(dtype).float().reshape(x.shape)
        low, high, tail = y[..., :r], y[..., r : 2 * r], y[..., 2 * r :]
        cross_low, cross_high = high * s, low * s
        if round_cross:
            cross_low = cross_low.to(dtype).float()
            cross_high = cross_high.to(dtype).float()
        low, high = (low * c).to(dtype).float(), (high * c).to(dtype).float()
        out.append(torch.cat((low - cross_low, high + cross_high, tail), dim=-1).to(dtype))
    return tuple(out)


@host_kernel
def fused_backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    dtype, r = q.dtype, cos.shape[-1]
    c, s = cos.to(dtype).float()[None], sin.to(dtype).float()[None]
    grads, weight_grads = [], []
    for g, x, w in ((grad_q_out, q, weight_q), (grad_k_out, k, weight_k)):
        n, g = w.shape[0], g.float()
        low, high, tail = g[..., :r], g[..., r : 2 * r], g[..., 2 * r :]
        d = torch.cat((low * c + high * s, high * c - low * s, tail), dim=-1)
        d, rows = norm_rows(d, n), norm_rows(x, n)
        rstd = torch.rsqrt(tree(rows * rows) / n + eps)[..., None]
        wd = w.float() * d
        coef = rstd * rstd * rstd * (tree(wd * rows) / n)[..., None]
        grads.append((rstd * wd - rows * coef).reshape(x.shape).to(dtype))
        weight_grads.append((d * rows * rstd).flatten(0, -2).sum(0).to(dtype))
    return (*grads, *weight_grads)


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    return fused_forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross)


def backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    return fused_backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps)
