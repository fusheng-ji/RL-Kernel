# SPDX-License-Identifier: Apache-2.0
"""Accuracy vs FP64 and batch invariance for the INK-56 WS1 LM head and O projection.

Ours (lm_head_logprob_tc, lm_head_logprob_fused, lm_head_logprob, o_residual) against the
eager cuBLAS paths. Batch invariance: the first T rows computed as a batch of T, and rows
{0, T/2, T-1} computed alone, against the same rows inside the full 4096-row batch.
"""
import json
import sys

import torch
import torch.nn.functional as F

from rl_engine.backends.shared.triton.inkling2_ws1.o_residual import o_residual_forward
from rl_engine.models.inkling2.lm_head_logprob import (
    lm_head_logprob,
    lm_head_logprob_fused,
    lm_head_logprob_tc,
)

H, V, VALID, CAP, T = 2304, 201024, 200058, 30.0, 4096
O_IN = 3072
PREFIXES = (1, 64, 1024)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
dev = "cuda"
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
weight = (torch.randn(V, H, device=dev) * 0.02).bfloat16()
targets = torch.randint(0, VALID, (T,), device=dev)


def cublas_eager(h, w, t):
    logits = F.linear(h, w[:VALID]).float()
    capped = CAP * torch.tanh(logits / CAP)
    return torch.log_softmax(capped, dim=-1).gather(1, t[:, None])[:, 0]


def cublas_fp32(h, w, t):
    logits = F.linear(h.float(), w[:VALID].float())
    capped = CAP * torch.tanh(logits / CAP)
    return torch.log_softmax(capped, dim=-1).gather(1, t[:, None])[:, 0]


IMPLS = {
    "ours_tc (v3)": lambda h, w, t: lm_head_logprob_tc(h, w, t, validate=False),
    "ours_ffma_fused (v2)": lambda h, w, t: lm_head_logprob_fused(h, w, t, validate=False),
    "ours_ffma (v1)": lambda h, w, t: lm_head_logprob(h, w, t),
    "cublas_bf16_eager": cublas_eager,
    "cublas_fp32_eager": cublas_fp32,
}


def golden():
    w = weight[:VALID].double()
    lp = torch.empty(T, dtype=torch.float64, device=dev)
    dh = torch.empty(T, H, dtype=torch.float64, device=dev)
    for s in range(0, T, 256):
        h = hidden[s : s + 256].double()
        raw = h @ w.T
        th = torch.tanh(raw / CAP)
        capped = CAP * th
        lse = torch.logsumexp(capped, dim=-1)
        tt = targets[s : s + 256]
        lp[s : s + 256] = capped.gather(1, tt[:, None])[:, 0] - lse
        g = -torch.softmax(capped, dim=-1)
        g.scatter_add_(1, tt[:, None], torch.ones_like(tt[:, None], dtype=g.dtype))
        dh[s : s + 256] = (g * (1 - th * th)) @ w
        del raw, th, capped, g
    return lp, dh


def fwd_bwd(fn, h, t):
    h = h.detach().clone().requires_grad_()
    w = weight.detach().clone().requires_grad_()
    out = fn(h, w, t)
    out.sum().backward()
    return out.detach().double(), h.grad.double(), w.grad


def maxdiff(a, b):
    return float((a - b).abs().max())


def main(out_path):
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    import triton

    res["triton"] = triton.__version__
    g_lp, g_dh = golden()
    lm = {}
    for name, fn in IMPLS.items():
        lp, dh, dw = fwd_bwd(fn, hidden, targets)
        _, _, dw2 = fwd_bwd(fn, hidden, targets)
        row = {
            "logp_max_abs_err_vs_fp64": maxdiff(lp, g_lp),
            "logp_mean_abs_err_vs_fp64": float((lp - g_lp).abs().mean()),
            "dh_max_abs_err_vs_fp64": maxdiff(dh, g_dh),
            "dw_run_to_run_bitwise": bool(torch.equal(dw, dw2)),
        }
        bi_lp, bi_dh = 0.0, 0.0
        for n in PREFIXES:
            lp_n, dh_n, _ = fwd_bwd(fn, hidden[:n], targets[:n])
            bi_lp = max(bi_lp, maxdiff(lp_n, lp[:n]))
            bi_dh = max(bi_dh, maxdiff(dh_n, dh[:n]))
        for r in (0, T // 2, T - 1):
            lp_r, dh_r, _ = fwd_bwd(fn, hidden[r : r + 1], targets[r : r + 1])
            bi_lp = max(bi_lp, maxdiff(lp_r, lp[r : r + 1]))
            bi_dh = max(bi_dh, maxdiff(dh_r, dh[r : r + 1]))
        row["logp_batch_variance_max_abs"] = bi_lp
        row["dh_batch_variance_max_abs"] = bi_dh
        lm[name] = row
        print(name, row, flush=True)
        torch.cuda.empty_cache()
    res["lm_head"] = lm

    a = torch.randn(T, O_IN, device=dev, dtype=torch.bfloat16)
    wo = (torch.randn(H, O_IN, device=dev) * 0.02).bfloat16()
    resid = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    g_o = a.double() @ wo.double().T + resid.double()
    o_impls = {
        "ours_o_residual": lambda x, r: o_residual_forward(x, r, wo, None, torch.float32),
        "cublas_bf16_eager": lambda x, r: (F.linear(x, wo) + r).float(),
        "cublas_fp32_eager": lambda x, r: F.linear(x.float(), wo.float()) + r.float(),
    }
    oproj = {}
    for name, fn in o_impls.items():
        full = fn(a, resid).double()
        bi = 0.0
        for n in PREFIXES:
            bi = max(bi, maxdiff(fn(a[:n], resid[:n]).double(), full[:n]))
        for r in (0, T // 2, T - 1):
            bi = max(bi, maxdiff(fn(a[r : r + 1], resid[r : r + 1]).double(), full[r : r + 1]))
        oproj[name] = {"max_abs_err_vs_fp64": maxdiff(full, g_o), "batch_variance_max_abs": bi}
        print(name, oproj[name], flush=True)
    res["o_residual"] = oproj
    res["shapes"] = {"tokens": T, "hidden": H, "vocab_rows": V, "valid": VALID, "o_in": O_IN,
                     "prefixes": PREFIXES, "alone_rows": [0, T // 2, T - 1]}
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
