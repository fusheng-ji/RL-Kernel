# SPDX-License-Identifier: Apache-2.0
"""AK3: sha256 of every output of a fixed workload (forward in the three modes + backward).

Inputs come from a CPU generator, so they are the same bytes on every machine.  The file is
written with sorted keys; two runs on the same GPU type and software must give identical files.
"""

import hashlib
import json
import sys

import torch

from rl_engine.models.inkling2 import strict_attention as sa

HQ, HKV, D, E = 24, 8, 128, 1024
LENGTHS = [3000, 1029, 64, 1, 700]


def sha(t):
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def inputs():
    gen = torch.Generator().manual_seed(56)
    total = sum(LENGTHS)
    q = (torch.randn(total, HQ, D, generator=gen) * 2.0).bfloat16().cuda()
    k = (torch.randn(total, HKV, D, generator=gen) * 2.0).bfloat16().cuda()
    v = torch.randn(total, HKV, D, generator=gen).bfloat16().cuda()
    rel = (torch.randn(total, HQ, E, generator=gen) * 0.5).bfloat16().cuda()
    g_out = torch.randn(total, HQ, D, generator=gen).cuda()
    g_lse = torch.randn(total, HQ, generator=gen).cuda()
    cu = torch.tensor([0] + torch.tensor(LENGTHS).cumsum(0).tolist(), dtype=torch.int32).cuda()
    return q, k, v, rel, g_out, g_lse, cu


def main(out_path):
    q, k, v, rel, g_out, g_lse, cu = inputs()
    total = q.shape[0]
    dev = dict(dtype=torch.int32, device="cuda")
    out = {"gpu": torch.cuda.get_device_name(), "lengths": LENGTHS}
    for is_local in (True, False):
        tag = "local" if is_local else "full"
        o, lse = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
        out[f"{tag}/varlen_out"], out[f"{tag}/varlen_lse"] = sha(o), sha(lse)
        # chunked prefill, chunk 37, all chunks in one launch
        cu_q, starts, kv_starts = [0], [], []
        bounds = cu.tolist()
        for a, b in zip(bounds[:-1], bounds[1:]):
            for s in range(0, b - a, 37):
                cu_q.append(cu_q[-1] + min(37, b - a - s))
                starts.append(s)
                kv_starts.append(a)
        oc, lc = sa.strict_relative_attention_chunk(
            q,
            k,
            v,
            rel,
            torch.tensor(cu_q, **dev),
            torch.tensor(starts, **dev),
            torch.tensor(kv_starts, **dev),
            is_local=is_local,
        )
        # paged decode of every token: page 128, pages in reverse order
        pages = [(n + 127) // 128 for n in LENGTHS]
        table = torch.zeros(len(LENGTHS), max(pages), dtype=torch.int32)
        k_cache = torch.full((sum(pages) * 128, HKV, D), float("nan"), dtype=k.dtype, device="cuda")
        v_cache = torch.full_like(k_cache, float("nan"))
        page = sum(pages)
        for i, (a, n) in enumerate(zip(bounds[:-1], LENGTHS)):
            for p in range(pages[i]):
                page -= 1
                table[i, p] = page
                m = min(128, n - p * 128)
                k_cache[page * 128 : page * 128 + m] = k[a + p * 128 : a + p * 128 + m]
                v_cache[page * 128 : page * 128 + m] = v[a + p * 128 : a + p * 128 + m]
        seq = torch.repeat_interleave(torch.arange(len(LENGTHS)), torch.tensor(LENGTHS))
        pos = torch.cat([torch.arange(n) for n in LENGTHS]).int().cuda()
        for pack in (False, True):  # unpacked and GQA-packed decode
            od, ld = sa.strict_relative_attention_paged(
                q,
                k_cache,
                v_cache,
                rel,
                torch.arange(total + 1, **dev),
                pos,
                table.cuda()[seq.cuda()],
                is_local=is_local,
                pack_gqa=pack,
            )
            name = "packed" if pack else "unpacked"
            out[f"{tag}/decode_{name}_equals_varlen"] = bool(
                torch.equal(od, o) and torch.equal(ld, lse)
            )
        out[f"{tag}/chunk_equals_varlen"] = bool(torch.equal(oc, o) and torch.equal(lc, lse))
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
        o2, l2 = sa.strict_relative_attention(*leaves, cu, is_local=is_local)
        torch.autograd.backward((o2, l2), (g_out, g_lse))
        for name, t in zip(("dq", "dk", "dv", "drel"), leaves):
            out[f"{tag}/{name}"] = sha(t.grad)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
