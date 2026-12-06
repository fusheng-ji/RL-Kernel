"""QW4-17 probe 2: where vLLM 0.33 packed decode and the canonical recurrence differ (out vs state, per BV)."""
import json, sys
import torch
import rl_engine.backends.shared.triton.linear_attn.gated_delta_rule as gdr
from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import gated_delta_rule_recurrent
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode as vdec,
)
H, HV, K, V = 16, 32, 128, 128
DEV = "cuda"
contract = GDNContract(H, HV, K, V, scale=K**-0.5, use_qk_l2norm=True)

def bits(t):
    t = t.contiguous(); return t.view(torch.int16 if t.element_size() == 2 else torch.int32)

def diff(a, b):
    ne = bits(a) != bits(b)
    return {"n_diff": int(ne.sum()), "n": a.numel(), "maxabs": float((a.float() - b.float()).abs().max())}

def case(B, blocks, sd, seed):
    g = torch.Generator().manual_seed(seed)
    qkv = torch.randn(B, 2 * H * K + HV * V, generator=g).bfloat16()
    a = torch.randn(B, HV, generator=g).bfloat16(); b = torch.randn(B, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g); dt = torch.randn(HV, generator=g)
    st = (torch.randn(blocks, HV, V, K, generator=g) * 0.1).to(sd)
    slots = 1 + torch.randperm(blocks - 1, generator=g)[:B]
    return [t.to(DEV) for t in (qkv, a, b, A_log, dt, st, slots)]

rows = []
for sd in (torch.float32, torch.bfloat16):
    for B in (1, 4, 64, 256):
        args = case(B, B + 3, sd, 17 + B)
        qkv, a, b, A_log, dt, st, slots = args
        res = {"state": str(sd)[6:], "B": B}
        outs = {}
        for bv in (4, 8, 32):
            gdr.BLOCK_V = bv
            with torch.no_grad():
                o, s = gated_delta_rule_recurrent(qkv, a, b, A_log, dt, st, slots, torch.arange(B + 1), contract=contract)
            outs[bv] = (o, s)
        gdr.BLOCK_V = 32
        for bv in (4, 8):
            res[f"ours_bv{bv}_vs_bv32"] = {"out": diff(outs[bv][0], outs[32][0]), "state": diff(outs[bv][1], outs[32][1])}
        vst = st.clone(); vo = torch.empty(B, 1, HV, V, device=DEV, dtype=torch.bfloat16)
        vdec(mixed_qkv=qkv, a=a, b=b, A_log=A_log, dt_bias=dt, scale=K**-0.5, initial_state=vst, out=vo,
             ssm_state_indices=slots.int(), use_qk_l2norm_in_kernel=True)
        for bv in (4, 8, 32):
            res[f"vllm_vs_ours_bv{bv}"] = {"out": diff(vo[:, 0], outs[bv][0]), "state_slots": diff(vst[slots], outs[bv][1][slots]),
                                           "state_other": diff(vst, outs[bv][1])["n_diff"] - diff(vst[slots], outs[bv][1][slots])["n_diff"]}
        rows.append(res); print(json.dumps(res), flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
