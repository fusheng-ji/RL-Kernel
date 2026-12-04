# SPDX-License-Identifier: Apache-2.0
"""Fixed-input sha256 fingerprints of every MoE kernel output and gradient.

Inputs come from a CPU generator, so they are the same bytes on every machine
with the same torch version.  Run it twice in separate processes: the two JSON
files must be identical (run-to-run determinism, forward and backward).  The
in-process checks (sub-batch, permutation, EP8 shards, both w13 layouts) must
all be true.  ``same_as_reference`` compares with another machine's file
(for example B200); it is informational, since bits may differ between
architectures.

Usage: determinism_hashes.py OUT.json [--reference ref.json]
"""

from __future__ import annotations

import hashlib
import json
import sys

import torch

from rl_engine.models.inkling2 import moe_triton as moe
from rl_engine.models.inkling2.expert_merge import merge_expert_rows

E, D, F, K, T = 128, 2304, 1152, 8, 1024


def sha(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


def main() -> int:
    out_path = sys.argv[1]
    gen = torch.Generator().manual_seed(20261204)
    x0 = (torch.randn(T, D, generator=gen) * 0.5).bfloat16().cuda()
    w13_0 = (torch.randn(E, 2, F, D, generator=gen) * 0.03).bfloat16().cuda()
    w2_0 = (torch.randn(E, D, F, generator=gen) * 0.03).bfloat16().cuda()
    gate0 = (torch.randn(E, D, generator=gen) * 0.02).bfloat16().cuda()
    bias = (torch.randn(E, generator=gen) * 0.01).cuda()
    d_out = torch.randn(T, D, generator=gen).bfloat16().cuda()
    d_logits = torch.randn(T, E, generator=gen).cuda()

    x = x0.clone().requires_grad_()
    w13 = w13_0.clone().requires_grad_()
    w2 = w2_0.clone().requires_grad_()
    gate = gate0.clone().requires_grad_()

    logits = moe.router_gate_logits(x, gate)
    logits.backward(d_logits)
    route = moe.route_tokens(x0, gate0, bias)
    ids, weights = route.expert_indices, route.weights.detach()
    rows, plan = moe.routed_expert_mlp(x, ids, w13, w2)
    merged = merge_expert_rows(rows, plan.source_to_routed, route_weights=weights)
    x.grad = None
    merged.backward(d_out)

    hashes = {
        "router_logits": sha(logits),
        "router_d_weight": sha(gate.grad),
        "route_ids": sha(ids),
        "route_weights": sha(weights),
        "routed_rows": sha(rows),
        "merged": sha(merged),
        "d_x": sha(x.grad),
        "d_w13": sha(w13.grad),
        "d_w2": sha(w2.grad),
    }
    x_ref = torch.zeros_like(x0).requires_grad_()
    moe.router_gate_logits(x_ref + x0, gate0).backward(d_logits)
    hashes["router_d_x"] = sha(x_ref.grad)

    src = rows.detach().index_select(0, plan.source_to_routed.reshape(-1)).view(T, K, D)
    checks = {}
    with torch.no_grad():
        sub = torch.arange(0, T, 7, device="cuda")
        r_sub, p_sub = moe.routed_expert_mlp(x0[sub], ids[sub], w13_0, w2_0)
        got = r_sub.index_select(0, p_sub.source_to_routed.reshape(-1)).view(-1, K, D)
        checks["sub_batch_bitwise"] = bool(torch.equal(got, src[sub]))
        one = torch.tensor([5], device="cuda")
        r_one, p_one = moe.routed_expert_mlp(x0[one], ids[one], w13_0, w2_0)
        got = r_one.index_select(0, p_one.source_to_routed.reshape(-1)).view(-1, K, D)
        checks["single_token_bitwise"] = bool(torch.equal(got, src[one]))
        perm = torch.randperm(T, generator=gen).cuda()
        r_p, p_p = moe.routed_expert_mlp(x0[perm], ids[perm], w13_0, w2_0)
        got = r_p.index_select(0, p_p.source_to_routed.reshape(-1)).view(-1, K, D)
        checks["permutation_bitwise"] = bool(torch.equal(got, src[perm]))
        interleaved = w13_0.permute(0, 2, 1, 3).reshape(E, 2 * F, D).contiguous()
        r_i, _ = moe.routed_expert_mlp(
            x0, ids, interleaved, w2_0, w13_layout="interleaved", plan=plan
        )
        checks["interleaved_layout_bitwise"] = bool(torch.equal(r_i, rows.detach()))
        offsets = plan.expert_offsets.long()
        xs = x0.index_select(0, plan.row_token)
        ep_ok = True
        for rank in range(8):
            lo, hi = rank * 16, (rank + 1) * 16
            r0, r1 = int(offsets[lo]), int(offsets[hi])
            local = offsets[lo : hi + 1] - r0
            h = moe.grouped_gate_up_act(xs[r0:r1], w13_0[lo:hi].contiguous(), local)
            y = moe.grouped_down(h, w2_0[lo:hi].contiguous(), local)
            ep_ok &= bool(torch.equal(y, rows.detach()[r0:r1]))
        checks["ep8_shards_bitwise"] = ep_ok
        ref = torch._grouped_mm(
            xs, w13_0.reshape(E, 2 * F, D).transpose(1, 2), offs=plan.expert_offsets[1:]
        )
        g, u = ref[:, :F].float(), ref[:, F:].float()
        h = (4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))).bfloat16()
        ref = torch._grouped_mm(h, w2_0.transpose(1, 2), offs=plan.expert_offsets[1:])
        # informational: does the native grouped GEMM give the same bits here?
        checks["info_equal_torch_grouped_mm"] = bool(torch.equal(ref, rows.detach()))

    result = {
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "contract": moe.ARITHMETIC_CONTRACT,
        "hashes": hashes,
        "checks": checks,
    }
    if "--reference" in sys.argv:
        ref_hashes = json.load(open(sys.argv[sys.argv.index("--reference") + 1]))["hashes"]
        result["same_as_reference"] = {k: hashes[k] == ref_hashes.get(k) for k in hashes}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    gate = all(v for k, v in checks.items() if not k.startswith("info_"))
    print(json.dumps({"checks": checks, "gate": gate}))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())
