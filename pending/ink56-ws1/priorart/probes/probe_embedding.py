"""INK-06 token embedding prior art: forward gather and weight gradient.

    python probe_embedding.py <out.json> [rl_kernel_worktree]

Weight-gradient BI: three probe ids appear 1, 3 and 40 times as one contiguous block of
tokens; the block sits at the front, middle and back of buffers of T tokens whose other
(filler) ids never equal a probe id. The probe tokens carry the same upstream gradient rows
in every configuration, so dW[probe id] must not depend on T or the block position.
Reference: the probe block alone (T = 44). Forward: the probe rows must equal weight[id].
Run-to-run: full dW bitwise over 3 repeats at T = 1024 and T = 4096.
"""

import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, __import__("os").path.dirname(__file__))
from bi_sweep import Acc, env_header, record  # noqa: E402

OUT = sys.argv[1]
dev = "cuda"
V, H = 201024, 2304
SIZES = [44, 45, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2047, 2048, 3071, 3072, 3073, 3074,
         4095, 4096, 8192]
SEEDS = (0, 1, 2)
PROBE_IDS = (7, 150_001, 200_100)  # last one is a padded-vocabulary row (>= 200058)
COUNTS = (1, 3, 40)


def make(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = (torch.randn(V, H, device=dev, generator=g) * 0.02).bfloat16()
    block_ids = torch.cat([torch.full((c,), i, device=dev) for i, c in zip(PROBE_IDS, COUNTS)])
    perm = torch.randperm(block_ids.numel(), device=dev, generator=g)
    block_ids = block_ids[perm]  # interleave the duplicates inside the block
    block_up = torch.randn(block_ids.numel(), H, device=dev, generator=g).bfloat16()
    return w, block_ids, block_up


def buffer(seed, T, where, block_ids, block_up):
    n = block_ids.numel()
    g = torch.Generator(device=dev).manual_seed(10_000 + seed * 7919 + T)
    filler = torch.randint(0, V, (T - n,), device=dev, generator=g)
    for p in PROBE_IDS:
        filler = torch.where(filler == p, (filler + 1) % V, filler)
    up_f = torch.randn(T - n, H, device=dev, generator=g).bfloat16()
    off = {"front": 0, "middle": (T - n) // 2, "back": T - n}[where]
    ids = torch.cat([filler[:off], block_ids, filler[off:]])
    up = torch.cat([up_f[:off], block_up, up_f[off:]])
    return ids, up, off


def run_case(fwd_bwd, deterministic=False):
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    fwd, dw = Acc(), Acc()
    try:
        for seed in SEEDS:
            w, block_ids, block_up = make(seed)
            pid = torch.tensor(PROBE_IDS, device=dev)
            out_ref, dw_ref = fwd_bwd(block_ids, w, block_up)
            dw_ref = dw_ref.index_select(0, pid)
            exp = w.index_select(0, block_ids)
            fwd.add(out_ref, exp, f"seed={seed} alone")
            for T in SIZES:
                for where in ("front", "middle", "back"):
                    ids, up, off = buffer(seed, T, where, block_ids, block_up)
                    out, g = fwd_bwd(ids, w, up)
                    tag = f"seed={seed} T={T} {where}(offset {off})"
                    fwd.add(out[off: off + block_ids.numel()], exp, tag)
                    dw.add(g.index_select(0, pid), dw_ref, tag)
            del w
        rep = {}
        w, block_ids, block_up = make(0)
        for T in (1024, 4096):
            ids, up, _ = buffer(0, T, "middle", block_ids, block_up)
            ref = fwd_bwd(ids, w, up)[1]
            rep[f"T={T}"] = f"{sum(int(torch.equal(ref, fwd_bwd(ids, w, up)[1])) for _ in range(3))}/3"
    finally:
        torch.use_deterministic_algorithms(False)
    return {"fwd_rows_equal_weight_rows": fwd.dump(), "dW_probe_ids_BI": dw.dump(),
            "dW_full_run_to_run": rep, "sizes_T": SIZES, "positions": "front/middle/back",
            "seeds": list(SEEDS), "probe_id_counts": dict(zip(map(str, PROBE_IDS), COUNTS))}


def torch_embedding(ids, w, up):
    wl = w.detach().clone().requires_grad_(True)
    out = F.embedding(ids, wl)
    out.backward(up)
    return out.detach(), wl.grad


def liger_embedding(ids, w, up):
    from liger_kernel.ops.experimental.embedding import LigerEmbeddingFunction

    wl = w.detach().clone().requires_grad_(True)
    out = LigerEmbeddingFunction.apply(wl, ids)
    out.backward(up)
    return out.detach(), wl.grad


def index_embedding(ids, w, up):  # Megatron VocabParallelEmbedding with deterministic_mode=True
    wl = w.detach().clone().requires_grad_(True)
    out = wl[ids]
    out.backward(up)
    return out.detach(), wl.grad


results = {"env": env_header(), "shape": {"V": V, "H": H, "dtype": "bf16"}}
record(results, "torch F.embedding (default)", lambda: run_case(torch_embedding))
record(results, "torch F.embedding (use_deterministic_algorithms)", lambda: run_case(torch_embedding, True))
record(results, "weight[ids] indexing (Megatron deterministic_mode), default", lambda: run_case(index_embedding))
record(results, "weight[ids] indexing (Megatron deterministic_mode), use_deterministic_algorithms",
       lambda: run_case(index_embedding, True))
record(results, "Liger experimental LigerEmbeddingFunction", lambda: run_case(liger_embedding))
if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])

    def ours(ids, w, up):
        from rl_engine.models.inkling2.token_embedding import token_embedding_triton

        wl = w.detach().clone().requires_grad_(True)
        out = token_embedding_triton(ids, wl, validate=False)
        out.backward(up)
        return out.detach(), wl.grad

    record(results, "rl-kernel token_embedding_triton (this PR, reference)", lambda: run_case(ours))
json.dump(results, open(OUT, "w"), indent=1, default=str)
print("DONE", flush=True)
