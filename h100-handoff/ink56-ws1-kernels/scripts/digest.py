# SPDX-License-Identifier: Apache-2.0
"""Output/gradient sha256 and same-device checks for the INK-56 WS1 Triton rows.

Inputs come from a CPU generator, so every machine sees the same bits. For each
row: forward and gradient sha256 (run twice in separate processes, they must
match), plus boolean checks that compare against references on the same
device:

* ``ref_bitwise``: forward equals the reference expression bit for bit;
* ``rows_invariant``: a subset of rows equals the same rows of the full call;
* ``decode_bitwise`` / ``chunks_bitwise``: convolution decode and chunked
  prefill equal the full packed call;
* ``grad_bitwise``: gradients equal the unfused path (INK-32/40) or the
  ordered FP32 reference (INK-06).

    python digest.py --out digest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import torch

DEV = "cuda"


def sha(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cpu_randn(*shape, seed: int, scale: float = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(dtype).to(DEV)


def cpu_randint(high: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, high, (n,), generator=g).to(DEV)


def grads(fn, leaves, grad):
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    out = fn(*leaves)
    if isinstance(out, tuple):
        out = out[0]
    torch.autograd.backward(out, grad)
    return out.detach(), [t.grad for t in leaves]


def ink06() -> dict:
    from rl_engine.models.inkling2.token_embedding import token_embedding_triton

    vocab, hidden, tokens = 201024, 2304, 4096
    weight = cpu_randn(vocab, hidden, seed=1, scale=0.02)
    ids = cpu_randint(2048, tokens, seed=2)  # many repeated ids
    grad = cpu_randn(tokens, hidden, seed=3)
    out, (gw,) = grads(lambda w: token_embedding_triton(ids, w), [weight], grad)
    ref = torch.zeros(2048, hidden, device=DEV, dtype=torch.float32)
    for i, token in enumerate(ids.tolist()):
        ref[token] += grad[i].float()
    picked = torch.arange(0, tokens, 13, device=DEV)
    return {
        "fwd_sha256": sha(out),
        "grad_sha256": sha(gw),
        "ref_bitwise": torch.equal(out, torch.nn.functional.embedding(ids, weight)),
        "grad_bitwise": torch.equal(gw[:2048], ref.bfloat16()) and not gw[2048:].any().item(),
        "rows_invariant": torch.equal(token_embedding_triton(ids[picked], weight), out[picked]),
    }


DOCS = [700, 1, 2, 3, 1290, 37, 2063]


def _positions():
    return torch.cat([torch.arange(n) for n in DOCS]).to(DEV)


def _cu(lengths):
    out = [0]
    for n in lengths:
        out.append(out[-1] + n)
    return torch.tensor(out, device=DEV, dtype=torch.int32)


def _conv_checks(run, x, pos) -> dict:
    """run(rows, pos, cu, state) -> (out, next_state) on the selected rows."""
    channels = x.shape[1]
    full, final = run(
        slice(0, x.shape[0]),
        pos,
        _cu(DOCS),
        torch.zeros(len(DOCS), 3, channels, device=DEV, dtype=x.dtype),
    )
    start, length = DOCS[0] + DOCS[1] + DOCS[2] + DOCS[3], DOCS[4]
    doc = slice(start, start + length)
    state = torch.zeros(1, 3, channels, device=DEV, dtype=x.dtype)
    pieces = []
    for a, b in [(0, 1), (1, 3), (3, 515), (515, 1024), (1024, length)]:
        rows = slice(start + a, start + b)
        out, state = run(rows, pos[rows], _cu([b - a]), state)
        pieces.append(out)
    chunks = torch.equal(torch.cat(pieces), full[doc]) and torch.equal(state, final[4:5])
    state = torch.zeros(1, 3, channels, device=DEV, dtype=x.dtype)
    steps = []
    for i in range(96):
        rows = slice(start + i, start + i + 1)
        out, state = run(rows, pos[rows], _cu([1]), state)
        steps.append(out)
    decode = torch.equal(torch.cat(steps), full[start : start + 96])
    tail = slice(x.shape[0] - DOCS[-1], x.shape[0])  # a whole document, packed alone
    sub, _ = run(tail, pos[tail], None, None)
    return {
        "full": full,
        "chunks_bitwise": chunks,
        "decode_bitwise": decode,
        "rows_invariant": torch.equal(sub, full[tail]),
    }


def ink10(channels: int) -> dict:
    from rl_engine.models.inkling2.short_conv_triton import (
        inkling_short_conv,
        miles_short_conv_reference,
    )

    tokens = sum(DOCS)
    x = cpu_randn(tokens, channels, seed=10 + channels)
    weight = cpu_randn(channels, 1, 4, seed=11, scale=0.3, dtype=torch.float32)
    pos = _positions()
    grad = cpu_randn(tokens, channels, seed=12)
    out, (gx, gw) = grads(lambda a, w: inkling_short_conv(a, pos, w), [x, weight], grad)
    checks = _conv_checks(
        lambda rows, p, cu, st: inkling_short_conv(x[rows], p, weight, cu_seqlens=cu, state=st),
        x,
        pos,
    )
    full = checks.pop("full")
    return {
        "fwd_sha256": sha(out),
        "grad_sha256": sha(gx, gw),
        "ref_bitwise": torch.equal(out, miles_short_conv_reference(x, pos, weight=weight))
        and torch.equal(full, out),
        **checks,
    }


def ink16() -> dict:
    from rl_engine.models.inkling2.short_conv_triton import (
        dynamic_conv_coefficients,
        inkling_dynamic_conv_with_coefficients,
        inkling_dynamic_kv_conv,
        miles_short_conv_reference,
    )

    tokens = sum(DOCS)
    x = cpu_randn(tokens, 1024, seed=20)
    static_w = cpu_randn(4, 1024, seed=21, scale=0.3, dtype=torch.float32)
    proj = cpu_randn(32, 2304, seed=22, scale=0.02)
    din = cpu_randn(tokens, 2304, seed=23)
    pos = _positions()
    grad = cpu_randn(tokens, 1024, seed=24)
    out, gs = grads(
        lambda a, s, p, d: inkling_dynamic_kv_conv(a, pos, s, p, d, heads=8),
        [x, static_w, proj, din],
        grad,
    )
    coef = dynamic_conv_coefficients(din, proj)
    checks = _conv_checks(
        lambda rows, p, cu, st: inkling_dynamic_conv_with_coefficients(
            x[rows], p, static_w, coef[rows], heads=8, cu_seqlens=cu, state=st
        ),
        x,
        pos,
    )
    full = checks.pop("full")
    ref = miles_short_conv_reference(x, pos, static_w=static_w, coef=coef, heads=8)
    return {
        "fwd_sha256": sha(out),
        "coef_sha256": sha(coef),
        "grad_sha256": sha(*gs),
        "ref_bitwise": torch.equal(out, ref) and torch.equal(full, out),
        **checks,
    }


def ink17() -> dict:
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm
    from rl_engine.models.inkling2.attention_residual import attention_o_residual_triton

    tokens = 4096
    attention = cpu_randn(tokens, 3072, seed=30)
    weight = cpu_randn(2304, 3072, seed=31, scale=0.02)
    residual = cpu_randn(tokens, 2304, seed=32)
    grad = cpu_randn(tokens, 2304, seed=33)
    out, gs = grads(
        lambda a, r, w: attention_o_residual_triton(a, r, w), [attention, residual, weight], grad
    )
    composed = _triton_gemm(attention, weight.t(), output_dtype=torch.float32) + residual.float()
    invariant = True
    for rows in (1, 7, 64, 333):
        picked = torch.arange(rows, device=DEV) * 11 + 5
        part = attention_o_residual_triton(attention[picked], residual[picked], weight)
        invariant &= torch.equal(part, out[picked])
    return {
        "fwd_sha256": sha(out),
        "grad_sha256": sha(*gs),
        "ref_bitwise": torch.equal(out, composed.bfloat16()),
        "rows_invariant": invariant,
    }


def ink32() -> dict:
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob, lm_head_logprob_fused

    tokens = 256
    hidden = cpu_randn(tokens, 2304, seed=40)
    weight = cpu_randn(201024, 2304, seed=41, scale=0.05)
    targets = cpu_randint(200058, tokens, seed=42)
    targets[::17] = -100
    grad = cpu_randn(tokens, seed=43, dtype=torch.float32)
    out, gs = grads(lambda h, w: lm_head_logprob_fused(h, w, targets), [hidden, weight], grad)
    ref, ref_gs = grads(lambda h, w: lm_head_logprob(h, w, targets), [hidden, weight], grad)
    picked = torch.arange(0, tokens, 5, device=DEV)
    part = lm_head_logprob_fused(hidden[picked], weight, targets[picked])
    return {
        "fwd_sha256": sha(out),
        "grad_sha256": sha(*gs),
        "ref_bitwise": torch.equal(out, ref),
        "grad_bitwise": all(torch.equal(a, b) for a, b in zip(gs, ref_gs)),
        "rows_invariant": torch.equal(part, out[picked]),
    }


def ink32_tc() -> dict:
    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import materialized_logits
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

    tokens = 256
    hidden = cpu_randn(tokens, 2304, seed=60)
    weight = cpu_randn(201024, 2304, seed=61, scale=0.05)
    targets = cpu_randint(200058, tokens, seed=62)
    targets[::13] = -100
    grad = cpu_randn(tokens, seed=63, dtype=torch.float32)

    def run(rows):
        h = hidden[rows].clone().requires_grad_()
        w = weight.clone().requires_grad_()
        logp, lse = lm_head_logprob_tc(h, w, targets[rows], return_lse=True)
        logp.backward(grad[rows])
        return logp.detach(), lse, h.grad, w.grad

    logp, lse, dh, dw = run(torch.arange(tokens, device=DEV))
    picked = torch.arange(3, tokens, 11, device=DEV)
    part = run(picked)
    capped = 30.0 * torch.tanh(materialized_logits(hidden, weight[:200058]).double() / 30.0)
    ref_lse = torch.logsumexp(capped, dim=-1)
    logq = capped - ref_lse[:, None]
    ref_entropy = -(logq.exp() * logq).sum(-1)
    del capped, logq
    e_logp, e_lse, entropy = lm_head_logprob_tc(
        hidden, weight, targets, return_lse=True, return_entropy=True, validate=False
    )
    return {
        "fwd_sha256": sha(logp, lse),
        "grad_sha256": sha(dh, dw),
        "entropy_sha256": sha(entropy),
        "lse_within_1e-5_of_fp64": bool((lse.double() - ref_lse).abs().max().item() < 1e-5),
        "entropy_within_1e-4_of_fp64": bool(
            (entropy.double() - ref_entropy).abs().max().item() < 1e-4
        ),
        "logp_lse_same_with_entropy": torch.equal(e_logp, logp) and torch.equal(e_lse, lse),
        "padded_rows_zero_grad": not dw[200058:].any().item(),
        "rows_invariant": torch.equal(part[0], logp[picked])
        and torch.equal(part[1], lse[picked])
        and torch.equal(part[2], dh[picked]),
    }


def ink40() -> dict:
    from rl_engine.models.inkling2.vocab_logprob import vocab_logprob, vocab_logprob_fused

    tokens = 256
    raw = cpu_randn(tokens, 201024, seed=50, scale=20.0, dtype=torch.float32)
    targets = cpu_randint(200058, tokens, seed=51)
    targets[::19] = -100

    def run(fn, rows=None):
        leaf = (raw if rows is None else raw[rows]).clone().requires_grad_()
        tg = targets if rows is None else targets[rows]
        logp, lse = fn(leaf, tg, platform="cuda")
        (logp.sum() + 0.25 * lse.sum()).backward()
        return logp.detach(), lse.detach(), leaf.grad

    fused = run(vocab_logprob_fused)
    unfused = run(vocab_logprob)
    picked = torch.arange(0, tokens, 7, device=DEV)
    part = run(vocab_logprob_fused, picked)
    return {
        "fwd_sha256": sha(fused[0], fused[1]),
        "grad_sha256": sha(fused[2]),
        "ref_bitwise": torch.equal(fused[0], unfused[0]) and torch.equal(fused[1], unfused[1]),
        "grad_bitwise": torch.equal(fused[2], unfused[2]),
        "rows_invariant": torch.equal(part[0], fused[0][picked])
        and torch.equal(part[2], fused[2][picked]),
    }


ROWS = {
    "ink06_embedding": ink06,
    "ink10_short_conv_c2304": lambda: ink10(2304),
    "ink10_short_conv_c1024": lambda: ink10(1024),
    "ink16_dynamic_kv_conv": ink16,
    "ink17_o_residual": ink17,
    "ink32_lm_head_logprob": ink32,
    "ink32_lm_head_tc_v2": ink32_tc,
    "ink40_vocab_logprob": ink40,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    result: dict = {"capability": f"{props.major}.{props.minor}", "rows": {}}
    failed = []
    for name, fn in ROWS.items():
        row = fn()
        result["rows"][name] = row
        bad = [k for k, v in row.items() if isinstance(v, bool) and not v]
        failed += [f"{name}.{k}" for k in bad]
        print(name, "OK" if not bad else f"FAILED {bad}", flush=True)
        torch.cuda.empty_cache()
    result["failed_checks"] = failed
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("checks", "PASS" if not failed else f"FAIL {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
