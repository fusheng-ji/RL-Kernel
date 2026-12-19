# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""FP32 golden of QK-RMSNorm followed by a split rotary embedding, forward and backward.

Self-contained on purpose: this file is also the ``reference`` string of the SOL-ExecBench /
FlashInfer-Trace definitions. Statistics and gradients are computed in FP64; the storage
roundings the model performs (normalised value, tables, first product, and the second product
when ``round_cross``) are kept, and the last addition is returned in FP32.
"""

import torch


def _split(x, pairs):
    return x[..., :pairs], x[..., pairs : 2 * pairs], x[..., 2 * pairs :]


def _tables(cos, sin, dtype):
    """``[S, T, R]`` tables rounded to the activation dtype, broadcast over the batch."""
    return cos.to(dtype).double()[None], sin.to(dtype).double()[None]


def _norm(x, weight, eps):
    """FP64 rows ``(..., N)``, their reciprocal RMS, and the rows' flat view of ``weight``."""
    rows = x.double().flatten(-2).unflatten(-1, (-1, weight.shape[0]))
    rstd = torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
    return rows, rstd, weight.double()


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    """``(q_out, k_out)`` in FP32; inputs are ``[B, S, H, D]``."""
    c, s = _tables(cos, sin, q.dtype)
    pairs = cos.shape[-1]
    outputs = []
    for x, weight in ((q, weight_q), (k, weight_k)):
        rows, rstd, w = _norm(x, weight, eps)
        y = (rows * rstd * w).to(x.dtype).reshape(x.shape).double()
        low, high, tail = _split(y, pairs)

        def rounded(value, dtype=x.dtype):
            return value.to(dtype).double()

        cross_low, cross_high = high * s, low * s
        if round_cross:
            cross_low, cross_high = rounded(cross_low), rounded(cross_high)
        out = (rounded(low * c) - cross_low, rounded(high * c) + cross_high, tail)
        outputs.append(torch.cat(out, dim=-1).float())
    return tuple(outputs)


def backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    """``(grad_q, grad_k, grad_weight_q, grad_weight_k)`` in FP32 (roundings pass through)."""
    c, s = _tables(cos, sin, q.dtype)
    pairs = cos.shape[-1]
    grads, weight_grads = [], []
    for g, x, weight in ((grad_q_out, q, weight_q), (grad_k_out, k, weight_k)):
        low, high, tail = _split(g.double(), pairs)
        d_norm = torch.cat((low * c + high * s, high * c - low * s, tail), dim=-1)
        rows, rstd, w = _norm(x, weight, eps)
        d_norm = d_norm.reshape(rows.shape)
        dot = (d_norm * w * rows).mean(-1, keepdim=True)
        grads.append((rstd * w * d_norm - rows * rstd**3 * dot).reshape(x.shape).float())
        weight_grads.append((d_norm * rows * rstd).flatten(0, -2).sum(0).float())
    return (*grads, *weight_grads)


def generate_inputs(axes_and_scalars, device):
    """Every input: activations, weights near one, unit-circle tables, cotangents, scalars."""
    a = axes_and_scalars
    batch, seq, heads, dim = a["B"], a["S"], a["H"], a["D"]
    g = torch.Generator().manual_seed(200 + batch * 1009 + seq)

    def normal(*shape):
        return torch.randn(*shape, generator=g)

    angle = normal(seq, a["T"], a["R"]) * 20
    out = {
        "weight_q": 1 + 0.2 * normal(a["N"]),
        "weight_k": 1 + 0.2 * normal(a["N"]),
        "cos": angle.cos(),
        "sin": angle.sin(),
    }
    for name in ("q", "k", "grad_q_out", "grad_k_out"):
        out[name] = normal(batch, seq, heads, dim) * torch.exp(normal(batch, seq, heads, 1))
    tables = ("cos", "sin")
    out = {
        n: t.to(device, torch.float32 if n in tables else torch.bfloat16) for n, t in out.items()
    }
    # the per-head parameter set rounds both products and uses the larger eps
    per_head = a["N"] == a["D"]
    return {**out, "eps": 1e-5 if per_head else 1e-6, "round_cross": per_head}


def run(q, k, weight_q, weight_k, cos, sin, eps, round_cross, grad_q_out, grad_k_out):
    """One problem, both directions: outputs in the activation dtype."""
    out = forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross)
    grads = backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps)
    return tuple(t.to(q.dtype) for t in (*out, *grads))
