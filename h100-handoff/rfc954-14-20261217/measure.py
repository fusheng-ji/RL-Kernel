"""RFC #954 row 14: accuracy, CUDA/Triton agreement, L2 bits, L1/L2 latency and memory."""

import time

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.attention.deterministic_attn_d256 import DeterministicAttentionD256Op
from rl_engine.backends.shared.attention_d256 import PagedKVLayout
from rl_engine.backends.shared.triton.attention.deterministic_attn_d256 import (
    TritonDeterministicAttentionD256Op,
)
from rl_engine.reference.attention.d256_paged import d256_paged_attention_reference

HQ, HKV, D = 24, 4, 256
cuda, triton = DeterministicAttentionD256Op(), TritonDeterministicAttentionD256Op()


def rand(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).to(torch.bfloat16).cuda()


def packed(k, v, lengths, q_lens=None):
    return k.unsqueeze(2), v.unsqueeze(2), PagedKVLayout.packed(lengths, q_lens, device="cuda")


def golden(q, k, v):
    q = q.transpose(0, 1)
    k, v = (t.transpose(0, 1).repeat_interleave(HQ // HKV, 0) for t in (k, v))
    s = q @ k.transpose(1, 2) / 16.0
    n = k.size(1)
    future = torch.ones(n, n, dtype=torch.bool, device=s.device).triu(1)[n - q.size(1) :]
    return (torch.softmax(s.masked_fill(future, float("-inf")), -1) @ v).transpose(0, 1)


print("== accuracy, 200 tokens, unit-normal inputs")
n = 200
q, k, v, up = rand((n, HQ, D), 1), rand((n, HKV, D), 2), rand((n, HKV, D), 3), rand((n, HQ, D), 4)
spec, _ = d256_paged_attention_reference(
    q, *packed(k, v, [n])[:2], packed(k, v, [n])[2].page_table, [n], [n]
)
dbl = [t.double().requires_grad_() for t in (q, k, v)]
ref = golden(*dbl)
ref.backward(up.double())
fp32, grads = {}, {}
for name, op in (("cuda", cuda), ("triton", triton)):
    out = op.forward_with_lse(q, *packed(k, v, [n]), output_fp32=True)[0]
    fp32[name] = out
    print(
        f"{name}: fwd vs fp64 max abs {(out.double() - ref).abs().max().item():.3e} "
        f"(max |ref| {ref.abs().max().item():.3f}); "
        f"vs fp32 spec {(out.cpu() - spec).abs().max().item():.3e}"
    )
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    op(leaves[0], *packed(leaves[1], leaves[2], [n])).backward(up)
    grads[name] = [t.grad for t in leaves]
    for label, t, g in zip(("dQ", "dK", "dV"), leaves, dbl):
        err = (t.grad.double() - g.grad).abs().max().item()
        print(f"   {label} max abs err {err:.3e} / max |golden| {g.grad.abs().max().item():.3e}")
diff = (fp32["cuda"] - fp32["triton"]).abs()
same = (fp32["cuda"].to(torch.bfloat16) == fp32["triton"].to(torch.bfloat16)).float().mean().item()
print(f"cuda vs triton: fwd fp32 max abs {diff.max().item():.3e}, bf16 outputs equal {same:.6f}")
for label, a, b in zip(("dQ", "dK", "dV"), grads["cuda"], grads["triton"]):
    print(f"   {label} bf16 equal {(a == b).float().mean().item():.6f}")


def timed(fn, repeat=3):
    best = None
    for _ in range(repeat):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1e3
        best = elapsed if best is None else min(best, elapsed)
    return best


def sdpa(q, k, v, causal):
    return F.scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        is_causal=causal,
        enable_gqa=True,
    )


print("== latency ms (best of 3) / peak MiB above inputs, one request, Q24 KV4 D256")
for length in (8192, 32768):
    q, k, v, up = (rand((length, h, D), s) for h, s in ((HQ, 11), (HKV, 12), (HKV, 13), (HQ, 14)))
    full = packed(k, v, [length])
    last = packed(k, v, [length], [1])
    with torch.no_grad():
        prefill = cuda(q, *full)
        tail = cuda(q[-8:], *packed(k, v, [length], [8]))
        one = cuda(q[-1:], *last)
        print(
            f"L={length} bitwise: tail8==prefill {torch.equal(tail, prefill[-8:])}, "
            f"decode==prefill {torch.equal(one, prefill[-1:])}"
        )
    ops = [("cuda", cuda)] + ([("triton", triton)] if length == 8192 else [])
    for name, op in ops:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            f = timed(lambda: op(q, *full))
            d = timed(lambda: op(q[-1:], *last), repeat=5)
        fwd_mem = (torch.cuda.max_memory_allocated() - base) / 2**20
        torch.cuda.reset_peak_memory_stats()

        def train():
            leaves = [t.clone().requires_grad_() for t in (q, k, v)]
            op(leaves[0], *packed(leaves[1], leaves[2], [length])).backward(up)

        t = timed(train, repeat=2)
        mem = (torch.cuda.max_memory_allocated() - base) / 2**20
        print(
            f"L={length} {name}: prefill {f:.1f}, decode(1 tok) {d:.2f}, fwd+bwd {t:.1f}; "
            f"peak fwd {fwd_mem:.0f}, fwd+bwd {mem:.0f}"
        )
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.no_grad():
        f = timed(lambda: sdpa(q, k, v, True))
    fwd_mem = (torch.cuda.max_memory_allocated() - base) / 2**20
    torch.cuda.reset_peak_memory_stats()

    def native_train():
        leaves = [t.clone().requires_grad_() for t in (q, k, v)]
        sdpa(*leaves, True).backward(up.transpose(0, 1)[None])

    t = timed(native_train, repeat=2)
    mem = (torch.cuda.max_memory_allocated() - base) / 2**20
    print(
        f"L={length} torch SDPA (native): prefill {f:.1f}, fwd+bwd {t:.1f}; "
        f"peak fwd {fwd_mem:.0f}, fwd+bwd {mem:.0f}"
    )
