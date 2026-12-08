"""P4 probe: bytes, FP64 error and time of the generic Triton RL kernels that reduce with tl.sum.

Run from a tree (PYTHONPATH=<tree>) in one venv; compare the JSON files of two Triton versions or
two trees with `compare`. Inputs are drawn on the CPU from fixed seeds, and their digests are
recorded.
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
import traceback

import torch


def sha(t) -> str:
    raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def rel(a, ref) -> float:
    a, ref = a.detach().double(), ref.detach().double()
    return float((a - ref).norm() / ref.norm().clamp_min(1e-300))


def maxrel(a, ref) -> float:
    a, ref = a.detach().double(), ref.detach().double()
    return float(((a - ref).abs() / ref.abs().clamp_min(1e-30)).max())


def timed(fn, repeats=20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return statistics.median(out) * 1e3


def gen(seed, *shape, dtype=torch.float32, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(dtype)


def case_grpo():
    from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

    op = TritonGRPOLossOp()
    res = {}
    for spp in (8, 24, 100, 1000):
        r = gen(spp, 16 * spp).cuda()
        adv = op.group_advantages(r, samples_per_prompt=spp)
        r64 = r.double().view(16, spp)
        mean = r64.mean(1, keepdim=True)
        std = (r64.pow(2).mean(1, keepdim=True) - mean * mean).clamp_min(0).sqrt().clamp_min(1e-6)
        ref = ((r64 - mean) / std).view(-1)
        res[f"spp{spp}"] = {
            "in": sha(r),
            "adv": sha(adv),
            "rel_l2": rel(adv, ref),
            "max_abs": float((adv.double() - ref).abs().max()),
            "ms": timed(lambda r=r, spp=spp: op.group_advantages(r, samples_per_prompt=spp)),
        }
    # batch composition: the same first group of 8, alone-sized batch against one with a big group
    r = gen(77, 8 + 300).cuda()
    small = op.group_advantages(r[:16], group_boundaries=[0, 8, 16])
    mixed = op.group_advantages(r, group_boundaries=[0, 8, 308])
    res["composition"] = {
        "group8_same_bytes_next_to_group300": bool(torch.equal(small[:8], mixed[:8])),
        "small": sha(small[:8]),
        "mixed": sha(mixed[:8]),
    }
    return res


def _lse_ref(logits64, target):
    lse = torch.logsumexp(logits64, dim=-1)
    return logits64.gather(-1, target[:, None]).squeeze(-1) - lse, lse


def case_ratio_kl():
    from rl_engine.backends.shared.triton.loss.ratio_kl import TritonRatioKLOp

    op = TritonRatioKLOp()
    res = {}
    for name, v, dtype in (
        ("v32000_bf16", 32000, torch.bfloat16),
        ("v151936_f32", 151936, torch.float32),
    ):
        n = 64
        pol = gen(1, n, v, dtype=dtype, scale=3.0).cuda().requires_grad_()
        ref_l = gen(2, n, v, dtype=dtype, scale=3.0).cuda()
        act = torch.randint(0, v, (n,), generator=torch.Generator().manual_seed(3)).cuda()
        mask = torch.ones(n, dtype=torch.int32).cuda()
        lp64, _ = _lse_ref(pol.detach().double(), act)
        lr64, _ = _lse_ref(ref_l.double(), act)
        old = (lp64 + 0.05 * gen(4, n).cuda().double()).float()
        ratio, kl = op(pol, ref_l, act, mask, old)
        (ratio.sum() + kl.sum()).backward()
        d = lr64 - lp64
        res[name] = {
            "in": sha(pol),
            "ratio": sha(ratio),
            "kl": sha(kl),
            "grad": sha(pol.grad),
            "ratio_rel_l2": rel(ratio, torch.exp(lp64 - old.double())),
            "kl_rel_l2": rel(kl, torch.exp(d) - d - 1.0),
            "ms": timed(lambda: op(pol.detach(), ref_l, act, mask, old)),
        }
    return res


def case_bi_logp():
    from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
        TritonBatchInvariantLogpOp,
    )

    op = TritonBatchInvariantLogpOp()
    res = {}
    for name, v, dtype in (
        ("v32000_bf16", 32000, torch.bfloat16),
        ("v151936_f32", 151936, torch.float32),
    ):
        n = 64
        logits = gen(5, n, v, dtype=dtype, scale=3.0).cuda().requires_grad_()
        tgt = torch.randint(0, v, (n,), generator=torch.Generator().manual_seed(6)).cuda()
        out = op(logits, tgt)
        out.sum().backward()
        ref, _ = _lse_ref(logits.detach().double(), tgt)
        alone = op(logits.detach()[:1].contiguous(), tgt[:1])
        res[name] = {
            "in": sha(logits),
            "out": sha(out),
            "grad": sha(logits.grad),
            "rel_l2": rel(out, ref),
            "max_abs": float((out.detach().double() - ref).abs().max()),
            "row0_alone_same_bytes": bool(torch.equal(alone, out.detach()[:1])),
            "ms": timed(lambda: op(logits.detach(), tgt)),
        }
    return res


def case_linear_logp():
    from rl_engine.backends.shared.triton.logprob import linear_logp as ll

    res = {}
    n, d, v = 64, 1024, 32000
    for name, dtype in (("bf16", torch.bfloat16), ("f32", torch.float32)):
        h = gen(7, n, d, dtype=dtype).cuda().requires_grad_()
        w = gen(8, v, d, dtype=dtype, scale=0.05).cuda().requires_grad_()
        tgt = torch.randint(0, v, (n,), generator=torch.Generator().manual_seed(9)).cuda()
        ref, lse_ref = _lse_ref(h.detach().double() @ w.detach().double().t(), tgt)
        op = ll.TritonLinearLogpOp()
        out = op(h, w, tgt)
        out.sum().backward()
        res[f"fused_{name}"] = {
            "in": sha(h),
            "out": sha(out),
            "dh": sha(h.grad),
            "dw": sha(w.grad),
            "rel_l2": rel(out, ref),
            "max_abs": float((out.detach().double() - ref).abs().max()),
            "ms": timed(lambda: op(h.detach(), w.detach(), tgt)),
        }
        det = ll.triton_deterministic_linear_logp(h.detach(), w.detach(), tgt)
        logp, lse = det[0], det[1]
        res[f"det_{name}"] = {
            "logp": sha(logp),
            "lse": sha(lse),
            "rel_l2": rel(logp, ref),
            "lse_rel_l2": rel(lse, lse_ref),
            "ms": timed(lambda: ll.triton_deterministic_linear_logp(h.detach(), w.detach(), tgt)),
        }
    return res


def case_vocab_stats():
    from rl_engine.backends.shared.triton.logprob import vocab_parallel_logp as vp

    res = {}
    for name, dtype in (("bf16", torch.bfloat16), ("f32", torch.float32)):
        logits = gen(10, 64, 32768, dtype=dtype, scale=3.0).cuda()
        tmax, tsum = vp.triton_vocab_tile_stats(logits, 0, 32000, 8)
        l64 = logits.double()[:, :32000]
        ref_lse = torch.logsumexp(l64, -1)
        m = tmax.double().max(1).values
        got = m + torch.log((tsum.double() * torch.exp(tmax.double() - m[:, None])).sum(1))
        res[name] = {
            "in": sha(logits),
            "max": sha(tmax),
            "sum": sha(tsum),
            "lse_rel_l2": rel(got, ref_lse),
            "ms": timed(lambda: vp.triton_vocab_tile_stats(logits, 0, 32000, 8)),
        }
    return res


def case_rmsnorm():
    from rl_engine.backends.shared.triton.norm import rmsnorm as rn

    res = {}
    for name, hdim, dtype in (
        ("h4096_bf16", 4096, torch.bfloat16),
        ("h5120_bf16", 5120, torch.bfloat16),
        ("h4096_f32", 4096, torch.float32),
        ("h1536_f32", 1536, torch.float32),
    ):
        x = gen(11, 256, hdim, dtype=dtype).cuda()
        w = (1.0 + 0.1 * gen(12, hdim)).to(dtype).cuda()
        dy = gen(13, 256, hdim, dtype=dtype).cuda()
        y, rstd = rn.rmsnorm_triton_forward_with_rstd(x, w, 1e-6)
        back = rn.rmsnorm_triton_backward_rows(dy, x, w, rstd)
        dx = back[0] if isinstance(back, (tuple, list)) else back
        x64 = x.double()
        rstd_ref = torch.rsqrt(x64.pow(2).mean(-1) + 1e-6)
        res[name] = {
            "in": sha(x),
            "y": sha(y),
            "rstd": sha(rstd),
            "dx": sha(dx),
            "rstd_rel_l2": rel(rstd, rstd_ref),
            "rstd_max_rel": maxrel(rstd, rstd_ref),
            "ms": timed(lambda: rn.rmsnorm_triton_forward_with_rstd(x, w, 1e-6)),
            "ms_bwd": timed(lambda: rn.rmsnorm_triton_backward_rows(dy, x, w, rstd)),
        }
    return res


CASES = {
    "grpo": case_grpo,
    "ratio_kl": case_ratio_kl,
    "bi_logp": case_bi_logp,
    "linear_logp": case_linear_logp,
    "vocab_stats": case_vocab_stats,
    "rmsnorm": case_rmsnorm,
}


def cmd_run(args) -> int:
    import triton

    res = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability()),
        "cases": {},
    }
    rc = 0
    for name in args.cases.split(","):
        try:
            res["cases"][name] = CASES[name]()
        except Exception as exc:
            traceback.print_exc()
            res["cases"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            rc = 1
        print(name, json.dumps(res["cases"][name]), flush=True)
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    return rc


def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}/"))
    else:
        out[prefix[:-1]] = d
    return out


def cmd_compare(args) -> int:
    a, b = (json.load(open(p)) for p in (args.a, args.b))
    print(
        f"A: triton {a['triton']} torch {a['torch']}   B: triton {b['triton']} torch {b['torch']}"
    )
    fa, fb = _flat(a["cases"]), _flat(b["cases"])
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k), fb.get(k)
        leaf = k.rsplit("/", 1)[-1]
        if isinstance(va, str) or isinstance(va, bool) or isinstance(vb, str):
            mark = "same" if va == vb else "DIFF"
            if leaf == "in" and va != vb:
                mark = "INPUT DIFFERS"
            print(f"{mark:5s} {k}: {va} | {vb}")
        elif leaf.startswith("ms"):
            print(f"time  {k}: {va:.3f} | {vb:.3f} ms ({vb / va:.2f}x)")
        else:
            print(f"err   {k}: {va:.3e} | {vb:.3e}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cases", default=",".join(CASES))
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    sys.exit(cmd_run(a) if a.cmd == "run" else cmd_compare(a))
