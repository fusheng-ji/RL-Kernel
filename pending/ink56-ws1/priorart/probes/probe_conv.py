"""INK-10 / INK-16 short conv prior art: packed varlen BI, decode == full, state, grads.

    python probe_conv.py <out.json> [rl_kernel_worktree]

Packed-document probe: one probe document (length L in {1, 37, 300}) sits first, in the middle
or last among random filler documents in a packed buffer of T in {64, 1024, 4096} tokens
(T = L alone is the reference). Its output rows, input-gradient rows, per-document state
gradient and final state must not depend on T or the position. Three seeds.
Shared weight gradients: (a) "masked" - the upstream gradient is zero outside the probe
document, so dW must equal the probe-alone dW; (b) run-to-run, 3 repeats at T = 4096.
Decode == full: a document of 37 tokens; prefill 36 then decode 1 with the library's state
or cache, compared with row 36 of the full prefill (and a 20 + 17 chunked prefill where the
library has a state input).
"""

import importlib.util
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bi_sweep import Acc, env_header, record, sweep  # noqa: E402

OUT = sys.argv[1]
WT = sys.argv[2] if len(sys.argv) > 2 else None
dev = "cuda"
C, K = 2304, 4  # Inkling 2 Mini hidden; kernel size 4
CD, HEADS = 1024, 8  # dynamic K/V conv: channels / heads for the probe
LS = (1, 37, 300)
TS = (64, 1024, 4096)
SEEDS = (0, 1, 2)
SCALE_S, SCALE_D = (K + 1) ** -0.5, (2 * K + 1) ** -0.5


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def layout(seed, L, T, where):
    """Doc lengths with the probe document at index `idx`; returns (lengths, idx)."""
    if T == L:
        return [L], 0
    g = torch.Generator().manual_seed(seed * 100_003 + T * 31 + L)
    rest, fill = T - L, []
    while rest > 0:
        n = min(rest, int(torch.randint(1, 700, (1,), generator=g)))
        fill.append(n)
        rest -= n
    idx = {"first": 0, "middle": len(fill) // 2, "last": len(fill)}[where]
    return fill[:idx] + [L] + fill[idx:], idx


def build(seed, L, T, where, cw, state_fmt):
    """Packed inputs; the probe doc's x/dy/state are identical in every layout."""
    lens, idx = layout(seed, L, T, where)
    gp = torch.Generator(device=dev).manual_seed(seed)
    xp = torch.randn(L, cw, device=dev, generator=gp).bfloat16()
    dyp = torch.randn(L, cw, device=dev, generator=gp).bfloat16()
    stp = None if state_fmt is None else torch.randn(*state_fmt, device=dev, generator=gp).bfloat16()
    gf = torch.Generator(device=dev).manual_seed(77_000 + seed * 1009 + T)
    xs, dys, sts = [], [], []
    for i, n in enumerate(lens):
        if i == idx:
            xs.append(xp), dys.append(dyp), sts.append(stp)
        else:
            xs.append(torch.randn(n, cw, device=dev, generator=gf).bfloat16())
            dys.append(torch.randn(n, cw, device=dev, generator=gf).bfloat16())
            sts.append(None if state_fmt is None else
                       torch.randn(*state_fmt, device=dev, generator=gf).bfloat16())
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])
    state = None if state_fmt is None else torch.stack(sts)
    start = int(cu[idx])
    mask = torch.zeros(T, 1, device=dev, dtype=torch.bfloat16)
    mask[start:start + L] = 1
    return dict(x=torch.cat(xs), dy=torch.cat(dys), cu=cu, pos=pos, state=state, idx=idx,
                rows=slice(start, start + L), dy_masked=torch.cat(dys) * mask)


def packed_case(run, *, cw=C, state_fmt=None, has_bwd=True, has_dw=True, ls=LS, ts=TS, seeds=SEEDS):
    """run(b, dy) -> dict with out, [dx, dstate, final, dW...] for packed inputs b."""
    acc = {k: Acc() for k in ("out", "final", "dx", "dstate", "dextra", "dW_masked")}
    for seed in seeds:
        for L in ls:
            ref = build(seed, L, L, "first", cw, state_fmt)
            r_ref = run(ref, ref["dy"] if has_bwd else None)
            r_ref_m = r_ref
            for T in ts:
                if T <= L:
                    continue
                for where in ("first", "middle", "last"):
                    b = build(seed, L, T, where, cw, state_fmt)
                    tag = f"seed={seed} L={L} T={T} {where}"
                    r = run(b, b["dy"] if has_bwd else None)
                    rows, i = b["rows"], b["idx"]
                    acc["out"].add(r["out"][rows], r_ref["out"], tag)
                    if r.get("final") is not None:
                        acc["final"].add(r["final"][i], r_ref["final"][0], tag)
                    if has_bwd:
                        acc["dx"].add(r["dx"][rows], r_ref["dx"], tag)
                        if r.get("dstate") is not None:
                            acc["dstate"].add(r["dstate"][i], r_ref["dstate"][0], tag)
                        if r.get("dextra") is not None:
                            acc["dextra"].add(r["dextra"][rows], r_ref["dextra"], tag)
                        if has_dw:
                            rm = run(b, b["dy_masked"])
                            for k in rm:
                                if k.startswith("dW"):
                                    acc["dW_masked"].add(rm[k], r_ref_m[k], f"{tag} {k}")
    out = {k: v.dump() for k, v in acc.items() if v.n}
    if has_bwd and has_dw:
        b = build(0, 300, 4096, "middle", cw, state_fmt)
        r0 = run(b, b["dy"])
        same = 0
        for _ in range(3):
            r1 = run(b, b["dy"])
            same += int(all(torch.equal(r0[k], r1[k]) for k in r0 if k.startswith("dW")))
        out["dW_run_to_run_T4096"] = f"{same}/3"
    out["grid"] = {"L": list(ls), "T": list(ts), "positions": "first/middle/last doc", "seeds": list(seeds)}
    return out


# ----------------------------------------------------------------------------- Miles (reference)
def miles_short_conv(x, positions, weight=None, static_w=None, coef=None, heads=1):
    """Miles ShortConv.forward (miles/backends/torchtitan_utils/models/inkling2/layers.py),
    verbatim math; x_f[:-lag] replaced by pad-then-slice so documents shorter than K run."""
    x_f = x.float()
    dynamic = static_w is not None
    if dynamic:
        width = static_w.shape[0]
        dyn = coef.float().view(x.shape[0], heads, width)
        static = static_w.float()
        head_dim = x.shape[-1] // heads
    else:
        width = weight.shape[-1]
        static = weight.squeeze(1).to(x.dtype).float()
    acc = x_f
    for lag in range(width):
        shifted = x_f if lag == 0 else F.pad(x_f, (0, 0, lag, 0))[: x.shape[0]]
        shifted = shifted * (positions >= lag).unsqueeze(-1)
        if dynamic:
            kernel = static[lag] + dyn[:, :, lag].repeat_interleave(head_dim, dim=-1)
        else:
            kernel = static[:, width - 1 - lag]
        acc = acc + shifted * kernel
    return (acc * ((2 * width + 1) ** -0.5 if dynamic else (width + 1) ** -0.5)).to(x.dtype)


W_STATIC = None


def weights():
    g = torch.Generator(device=dev).manual_seed(4242)
    w = (torch.randn(C, 1, K, device=dev, generator=g) * 0.3).bfloat16()
    sw = torch.randn(K, CD, device=dev, generator=g) * 0.3
    return w, sw


def miles_static(b, dy):
    w, _ = weights()
    x = b["x"].clone().requires_grad_(True)
    wl = w.clone().requires_grad_(True)
    out = miles_short_conv(x, b["pos"], weight=wl)
    if dy is None:
        return {"out": out.detach()}
    out.backward(dy)
    return {"out": out.detach(), "dx": x.grad, "dW": wl.grad}


def coef_for(b):
    # coefficients follow the token, not the slot: derive them from x so the probe doc keeps its own
    return (b["x"][:, :HEADS * K].float() * 0.1).bfloat16()


def miles_dynamic(b, dy):
    _, sw = weights()
    x = b["x"].clone().requires_grad_(True)
    c = coef_for(b).clone().requires_grad_(True)
    swl = sw.clone().requires_grad_(True)
    out = miles_short_conv(x, b["pos"], static_w=swl, coef=c, heads=HEADS)
    if dy is None:
        return {"out": out.detach()}
    out.backward(dy)
    return {"out": out.detach(), "dx": x.grad, "dextra": c.grad, "dW_static": swl.grad}


# ----------------------------------------------------------------------------- FLA
def fla_run(residual):
    from fla.modules.conv.causal_conv1d import causal_conv1d

    def run(b, dy):
        w, _ = weights()
        w2 = w.squeeze(1).contiguous()
        x = b["x"].clone().requires_grad_(True)
        wl = w2.clone().requires_grad_(True)
        st = b["state"].clone().requires_grad_(True)
        y, fin = causal_conv1d(x[None], wl, None, x[None] if residual else None, st, True, None,
                               backend="triton", cu_seqlens=b["cu"].long())
        y = y[0]
        if dy is None:
            return {"out": y.detach(), "final": fin.detach()}
        y.backward(dy)
        return {"out": y.detach(), "final": fin.detach(), "dx": x.grad, "dstate": st.grad, "dW": wl.grad}

    return run


def fla_decode():
    from fla.modules.conv.causal_conv1d import causal_conv1d
    from fla.modules.conv.triton.ops import causal_conv1d_update

    w, _ = weights()
    w2 = w.squeeze(1).contiguous()
    res = {}
    for seed in SEEDS:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(37, C, device=dev, generator=g).bfloat16()
        cu = lambda n: torch.tensor([0, n], device=dev)  # noqa: E731
        full, _ = causal_conv1d(x[None], w2, None, x[None], None, False, None, cu_seqlens=cu(37))
        _, st = causal_conv1d(x[None, :36], w2, None, x[None, :36], None, True, None, cu_seqlens=cu(36))
        dec, _ = causal_conv1d(x[None, 36:], w2, None, x[None, 36:], st, False, None, cu_seqlens=cu(1))
        upd = causal_conv1d_update(x[36:37], st.clone(), x[36:37], w2)
        upd = upd[0] if isinstance(upd, tuple) else upd
        p1, st1 = causal_conv1d(x[None, :20], w2, None, x[None, :20], None, True, None, cu_seqlens=cu(20))
        p2, _ = causal_conv1d(x[None, 20:], w2, None, x[None, 20:], st1, False, None, cu_seqlens=cu(17))
        res.setdefault("decode_via_causal_conv1d(initial_state)", []).append(torch.equal(dec[0, 0], full[0, 36]))
        res.setdefault("decode_via_causal_conv1d_update", []).append(torch.equal(upd.reshape(-1), full[0, 36]))
        res.setdefault("chunked_prefill_20+17", []).append(torch.equal(p2[0], full[0, 20:]))
    return {k: f"{sum(v)}/{len(v)} seeds bitwise" for k, v in res.items()}


# ----------------------------------------------------------------------------- vLLM Inkling sconv
def vllm_sconv_mod():
    import vllm  # noqa: F401

    root = os.path.dirname(importlib.util.find_spec("vllm").origin)
    return load("vllm_inkling_sconv", os.path.join(root, "models/inkling/nvidia/ops/sconv.py"))


def vllm_meta(cu, pos_abs, req_lens_total, N=16):
    """Paged metadata: request r owns ceil(total_r / N) consecutive blocks."""
    nreq = len(req_lens_total)
    nb = [math.ceil(n / N) for n in req_lens_total]
    base = [0] + list(torch.tensor(nb).cumsum(0))[:-1]
    maxb = max(nb)
    bt = torch.zeros(nreq, maxb, dtype=torch.int32, device=dev)
    for r in range(nreq):
        bt[r, : nb[r]] = torch.arange(int(base[r]), int(base[r]) + nb[r], device=dev)
    lens = (cu[1:] - cu[:-1]).long()
    req = torch.repeat_interleave(torch.arange(nreq, device=dev), lens)
    qstart = cu[:-1].long()[req]
    slot = bt[req, pos_abs // N].long() * N + pos_abs % N
    return bt, req.int(), slot, qstart.int(), int(sum(nb))


def vllm_sconv_run(b, dy):
    m = vllm_sconv_mod()
    w, _ = weights()
    w2 = w.squeeze(1).contiguous()
    lens = (b["cu"][1:] - b["cu"][:-1]).tolist()
    bt, req, slot, qs, nblk = vllm_meta(b["cu"], b["pos"].long(), lens)
    cache = torch.zeros(nblk, 1, 16, C, device=dev, dtype=torch.bfloat16)
    y = m.fused_sconv(b["x"].contiguous(), w2, cache, b["pos"].long(), bt, req, slot, qs, 0, C, 16,
                      activation=None, use_residual=True)
    return {"out": y}


def vllm_sconv_decode():
    m = vllm_sconv_mod()
    w, _ = weights()
    w2 = w.squeeze(1).contiguous()
    ok_d, ok_c = [], []
    for seed in SEEDS:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(37, C, device=dev, generator=g).bfloat16()
        pos = torch.arange(37, device=dev)
        cu = torch.tensor([0, 37], device=dev, dtype=torch.int32)
        bt, req, slot, qs, nblk = vllm_meta(cu, pos, [37])
        cache = torch.zeros(nblk, 1, 16, C, device=dev, dtype=torch.bfloat16)
        full = m.fused_sconv(x, w2, cache, pos, bt, req, slot, qs, 0, C, 16, activation=None)
        for split in (36, 20):
            cache = torch.zeros_like(cache)
            m.fused_sconv(x[:split].contiguous(), w2, cache, pos[:split], bt, req[:split], slot[:split],
                          qs[:split], 0, C, 16, activation=None)
            n2 = 37 - split
            y2 = m.fused_sconv(x[split:].contiguous(), w2, cache, pos[split:], bt, req[split:], slot[split:],
                               torch.zeros(n2, device=dev, dtype=torch.int32), 0, C, 16, activation=None)
            (ok_d if split == 36 else ok_c).append(torch.equal(y2, full[split:]))
    return {"decode_1_after_36": f"{sum(ok_d)}/{len(ok_d)} seeds bitwise",
            "chunked_prefill_20+17": f"{sum(ok_c)}/{len(ok_c)} seeds bitwise"}


# ----------------------------------------------------------------------------- SGLang Inkling sconv
def sgl_sconv_mod():
    import sglang  # noqa: F401

    root = os.path.dirname(importlib.util.find_spec("sglang").origin)
    return load("sgl_inkling_sconv", os.path.join(root, "srt/models/inkling_common/kernels/sconv.py"))


def sgl_meta(cu, T):
    nseq = cu.numel() - 1
    lens = (cu[1:] - cu[:-1]).long()
    si = torch.repeat_interleave(torch.arange(nseq, device=dev), lens).int()
    return si, torch.arange(nseq, device=dev, dtype=torch.int64), cu.long()


def sgl_sconv_run(b, dy):
    m = sgl_sconv_mod()
    w, _ = weights()
    w2 = w.squeeze(1).contiguous()
    T = b["x"].shape[0]
    nseq = b["cu"].numel() - 1
    si, safe, cu = sgl_meta(b["cu"], T)
    cache = torch.zeros(nseq, K - 1, C, device=dev, dtype=torch.bfloat16)
    mask = torch.zeros(nseq, 1, 1, device=dev, dtype=torch.bool)
    y = m.causal_conv1d(b["x"].contiguous(), w2, cache, mask, safe, cu, si, activation=None,
                        use_residual=True, is_decode=False)
    return {"out": y}


def sgl_sconv_decode():
    m = sgl_sconv_mod()
    w, _ = weights()
    w2 = w.squeeze(1).contiguous()
    ok_d, ok_c = [], []
    for seed in SEEDS:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(37, C, device=dev, generator=g).bfloat16()
        one = torch.zeros(1, 1, 1, device=dev, dtype=torch.bool)
        z = torch.zeros(1, device=dev, dtype=torch.int64)
        full = m.causal_conv1d(x, w2, torch.zeros(1, K - 1, C, device=dev, dtype=torch.bfloat16), one, z,
                               torch.tensor([0, 37], device=dev), torch.zeros(37, device=dev, dtype=torch.int32),
                               activation=None, use_residual=True, is_decode=False)
        # decode: the cache holds the previous K-1 inputs, oldest first (Triton decode path)
        cache = x[33:36].clone()[None]
        dec = m.causal_conv1d(x[36:37].contiguous(), w2, cache, one, z, torch.tensor([0, 1], device=dev),
                              torch.zeros(1, device=dev, dtype=torch.int32), activation=None,
                              use_residual=True, is_decode=True)
        ok_d.append(torch.equal(dec[0], full[36]))
        # chunked extend with a valid cache (mask True): rows 20..36 with history x[17:20]
        c2 = m.causal_conv1d(x[20:].contiguous(), w2, x[17:20].clone()[None], ~one, z,
                             torch.tensor([0, 17], device=dev), torch.zeros(17, device=dev, dtype=torch.int32),
                             activation=None, use_residual=True, is_decode=False)
        ok_c.append(torch.equal(c2, full[20:]))
    return {"decode_1_after_36 (Triton decode kernel vs CUDA extend kernel)": f"{sum(ok_d)}/{len(ok_d)} seeds bitwise",
            "chunked_extend_20+17 (CUDA extend with cache)": f"{sum(ok_c)}/{len(ok_c)} seeds bitwise"}


# ----------------------------------------------------------------------------- vLLM / SGLang mamba causal_conv1d
def _mamba_fns(which):
    if which == "vllm":
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

        return causal_conv1d_fn, causal_conv1d_update, {}
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn, causal_conv1d_update

    return causal_conv1d_fn, causal_conv1d_update, {"sgl": True}


def _call_fn(fn, sgl, x, w, states, cu, idx, has):
    if sgl:
        return fn(x, w, None, states, cu, (cu[1:] - cu[:-1]).tolist(), cache_indices=idx,
                  has_initial_state=has, activation=None)
    return fn(x, w, None, states, cu, cache_indices=idx, has_initial_state=has, activation=None)


def mamba_run(which):
    def run(b, dy):
        fn, _, extra = _mamba_fns(which)
        w, _ = weights()
        w2 = w.squeeze(1).contiguous()
        nseq = b["cu"].numel() - 1
        # cache line 0 is vLLM's NULL_BLOCK_ID: sequences use lines 1..nseq
        states = torch.zeros(nseq + 1, K - 1, C, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        idx = torch.arange(1, nseq + 1, device=dev, dtype=torch.int32)
        x = b["x"].contiguous().t()  # (dim, tokens) view, dim-contiguous as in the vLLM layers
        y = _call_fn(fn, bool(extra), x, w2, states, b["cu"].int(), idx,
                     torch.zeros(nseq, device=dev, dtype=torch.bool))
        return {"out": y.t().contiguous(), "final": states[1:].transpose(1, 2).contiguous()}

    return run


def mamba_decode(which):
    fn, upd, extra = _mamba_fns(which)
    w, _ = weights()
    w2 = w.squeeze(1).contiguous()
    ok = []
    for seed in SEEDS:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(37, C, device=dev, generator=g).bfloat16()
        idx = torch.ones(1, device=dev, dtype=torch.int32)
        no = torch.zeros(1, device=dev, dtype=torch.bool)
        st = torch.zeros(2, K - 1, C, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        full = _call_fn(fn, bool(extra), x.t(), w2, st, torch.tensor([0, 37], device=dev, dtype=torch.int32),
                        idx, no).t()
        st = torch.zeros(2, K - 1, C, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        _call_fn(fn, bool(extra), x[:36].t(), w2, st, torch.tensor([0, 36], device=dev, dtype=torch.int32), idx, no)
        dec = upd(x[36:37].clone(), st, w2, None, activation=None, conv_state_indices=idx)
        ok.append(torch.equal(dec.reshape(-1), full[36]))
    return {"decode_update_after_36": f"{sum(ok)}/{len(ok)} seeds bitwise"}


# ----------------------------------------------------------------------------- ours (reference)
def ours_static(b, dy):
    from rl_engine.models.inkling2.short_conv_triton import inkling_short_conv

    w, _ = weights()
    x = b["x"].clone().requires_grad_(True)
    wl = w.clone().requires_grad_(True)
    st = b["state"].clone().requires_grad_(True)
    y, fin = inkling_short_conv(x, b["pos"], wl, cu_seqlens=b["cu"], state=st)
    if dy is None:
        return {"out": y.detach(), "final": fin.detach()}
    y.backward(dy)
    return {"out": y.detach(), "final": fin.detach(), "dx": x.grad, "dstate": st.grad, "dW": wl.grad}


def ours_dynamic(b, dy):
    from rl_engine.models.inkling2.short_conv_triton import inkling_dynamic_conv_with_coefficients

    _, sw = weights()
    x = b["x"].clone().requires_grad_(True)
    c = coef_for(b).clone().requires_grad_(True)
    swl = sw.clone().requires_grad_(True)
    y, _ = inkling_dynamic_conv_with_coefficients(x, b["pos"], swl, c, heads=HEADS)
    if dy is None:
        return {"out": y.detach()}
    y.backward(dy)
    return {"out": y.detach(), "dx": x.grad, "dextra": c.grad, "dW_static": swl.grad}


def ours_decode():
    from rl_engine.models.inkling2.short_conv_triton import inkling_short_conv

    w, _ = weights()
    ok_d, ok_c = [], []
    for seed in SEEDS:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(37, C, device=dev, generator=g).bfloat16()
        pos = torch.arange(37, device=dev)
        cu = lambda n: torch.tensor([0, n], device=dev, dtype=torch.int32)  # noqa: E731
        z = torch.zeros(1, K - 1, C, device=dev, dtype=torch.bfloat16)
        full, _ = inkling_short_conv(x, pos, w, cu_seqlens=cu(37), state=z)
        for split, sink in ((36, ok_d), (20, ok_c)):
            _, st = inkling_short_conv(x[:split], pos[:split], w, cu_seqlens=cu(split), state=z)
            y2, _ = inkling_short_conv(x[split:], pos[split:], w, cu_seqlens=cu(37 - split), state=st)
            sink.append(torch.equal(y2, full[split:]))
    return {"decode_1_after_36": f"{sum(ok_d)}/3 seeds bitwise", "chunked_prefill_20+17": f"{sum(ok_c)}/3 seeds bitwise"}


# ----------------------------------------------------------------------------- torch F.conv1d
def conv1d_sweep(L, n):
    w, _ = weights()

    def make(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        return {"x": torch.randn(n, C, L, device=dev, generator=g).bfloat16(), "w": w.clone()}

    def fn(x, w):
        return F.conv1d(F.pad(x, (K - 1, 0)), w, groups=C)

    sizes = [s for s in (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256) if s <= n]
    return sweep(fn, make, {"x": 0}, ["x", "w"], [0], n=n, sizes=sizes)


def conv_semantics():
    """Can the library reproduce Miles ShortConv (residual tap, (K+1)^-0.5 scale, FP32 math)?
    Libraries without a scale are fed the closest emulation: x' = bf16(s * x) as the input
    (and residual) with the bf16 weight, i.e. s * (conv(x) + x) up to the rounding of s * x;
    FLA gets weight' = bf16(s * w) and residual = bf16(s * x). Reference: Miles eager, T = 1024."""
    from fla.modules.conv.causal_conv1d import causal_conv1d

    b = build(0, 300, 1024, "middle", C, None)
    w, _ = weights()
    ref = miles_short_conv(b["x"], b["pos"], weight=w)
    xs = (b["x"].float() * SCALE_S).bfloat16()
    w2 = w.squeeze(1).contiguous()
    out = {}

    def cmp(name, y):
        out[name] = {"bitwise_equal_miles": bool(torch.equal(y, ref)),
                     "max_abs_vs_miles": (y.float() - ref.float()).abs().max().item()}

    ws = (w2.float() * SCALE_S).bfloat16()
    cmp("FLA causal_conv1d(weight=bf16(s*w), residual=bf16(s*x))",
        causal_conv1d(b["x"][None], ws, None, xs[None], None, False, None, cu_seqlens=b["cu"].long())[0][0])
    bx = dict(b, x=xs)
    try:
        cmp("vLLM Inkling fused_sconv(input bf16(s*x))", vllm_sconv_run(bx, None)["out"])
    except Exception as e:  # noqa: BLE001
        out["vLLM Inkling fused_sconv"] = repr(e)[:200]
    try:
        cmp("SGLang Inkling causal_conv1d(input bf16(s*x))", sgl_sconv_run(bx, None)["out"])
    except Exception as e:  # noqa: BLE001
        out["SGLang Inkling causal_conv1d"] = repr(e)[:200]
    try:
        y = mamba_run("vllm")(bx, None)["out"]
        cmp("vLLM mamba causal_conv1d_fn(input bf16(s*x)) + bf16 residual add", y + xs)
    except Exception as e:  # noqa: BLE001
        out["vLLM mamba"] = repr(e)[:200]
    if WT:
        cmp("rl-kernel inkling_short_conv (this PR)", ours_static(dict(b, state=torch.zeros(len(b["cu"]) - 1, K - 1, C,
                                                       device=dev, dtype=torch.bfloat16)), None)["out"])
    return out


results = {"env": env_header(), "shape": {"C_static": C, "K": K, "C_dynamic": CD, "heads": HEADS, "dtype": "bf16"}}
if WT:
    sys.path.insert(0, WT)
record(results, "Miles ShortConv eager (static, reference semantics)",
       lambda: packed_case(miles_static, has_dw=True))
record(results, "Miles ShortConv eager (dynamic K/V)", lambda: packed_case(miles_dynamic, cw=CD))
record(results, "FLA causal_conv1d triton (residual=x, state)",
       lambda: packed_case(fla_run(True), state_fmt=(C, K)))
record(results, "FLA causal_conv1d triton decode/chunked", fla_decode)
def fla_cuda_try():
    from fla.modules.conv.causal_conv1d import causal_conv1d

    w, _ = weights()
    x = torch.randn(1, 64, C, device=dev).bfloat16()
    causal_conv1d(x, w.squeeze(1).contiguous(), None, x, None, False, None, backend="cuda",
                  cu_seqlens=torch.tensor([0, 64], device=dev))
    return {"ran": True}


record(results, "FLA causal_conv1d backend=cuda", fla_cuda_try)
record(results, "vLLM Inkling fused_sconv (fwd only)", lambda: packed_case(vllm_sconv_run, has_bwd=False))
record(results, "vLLM Inkling fused_sconv decode/chunked", vllm_sconv_decode)
record(results, "SGLang Inkling causal_conv1d extend (CUDA JIT, fwd only)",
       lambda: packed_case(sgl_sconv_run, has_bwd=False))
record(results, "SGLang Inkling sconv decode/chunked", sgl_sconv_decode)
record(results, "vLLM mamba causal_conv1d_fn (fwd only)", lambda: packed_case(mamba_run("vllm"), has_bwd=False))
record(results, "vLLM mamba causal_conv1d_update decode", lambda: mamba_decode("vllm"))
record(results, "SGLang mamba causal_conv1d_fn triton (fwd only)", lambda: packed_case(mamba_run("sgl"), has_bwd=False))
record(results, "SGLang mamba causal_conv1d_update decode", lambda: mamba_decode("sgl"))
record(results, "torch F.conv1d depthwise, batch rows, L=64", lambda: conv1d_sweep(64, 256))
record(results, "torch F.conv1d depthwise, batch rows, L=1024", lambda: conv1d_sweep(1024, 64))
record(results, "Semantics: reproduce Miles ShortConv (static) bitwise?", conv_semantics)
if WT:
    record(results, "rl-kernel inkling_short_conv (this PR, reference)",
           lambda: packed_case(ours_static, state_fmt=(K - 1, C)))
    record(results, "rl-kernel inkling_dynamic_conv (this PR, reference)", lambda: packed_case(ours_dynamic, cw=CD))
    record(results, "rl-kernel short conv decode/chunked (this PR, reference)", ours_decode)
json.dump(results, open(OUT, "w"), indent=1, default=str)
print("DONE", flush=True)
