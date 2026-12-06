"""QW4-17 probe: BV/warps sensitivity of the canonical recurrence, vLLM 0.33 packed decode agreement, timing.

Qwen4 GDN geometry H=16, HV=32, K=V=128, one decode token per sequence.
"""

import json
import sys

import torch

import rl_engine.backends.shared.triton.linear_attn.gated_delta_rule as gdr
from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import gated_delta_rule_recurrent

H, HV, K, V = 16, 32, 128, 128
DEV = "cuda"
out_path = sys.argv[1]


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def same(a, b):
    return bool(torch.equal(bits(a), bits(b)))


def case(B, blocks, state_dtype, seed):
    g = torch.Generator().manual_seed(seed)
    qkv = torch.randn(B, 2 * H * K + HV * V, generator=g).bfloat16()
    a = torch.randn(B, HV, generator=g).bfloat16()
    b = torch.randn(B, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(HV, generator=g).bfloat16()
    state = (torch.randn(blocks, HV, V, K, generator=g) * 0.1).to(state_dtype)
    slots = 1 + torch.randperm(blocks - 1, generator=g)[:B]
    return [t.to(DEV) for t in (qkv, a, b, A_log, dt_bias, state, slots)]


contract = GDNContract(H, HV, K, V, scale=K**-0.5, use_qk_l2norm=True)
report = {"device": torch.cuda.get_device_name(), "cap": list(torch.cuda.get_device_capability())}


def ours(args, B):
    qkv, a, b, A_log, dt_bias, state, slots = args
    cu = torch.arange(B + 1)
    with torch.no_grad():
        return gated_delta_rule_recurrent(qkv, a, b, A_log, dt_bias, state, slots, cu, contract=contract)


rows = []
for state_dtype in (torch.float32, torch.bfloat16):
    for B in (1, 2, 4, 16, 64, 256):
        args = case(B, B + 3, state_dtype, 17 + B)
        base_out, base_state = ours(args, B)
        row = {"state": str(state_dtype).split(".")[-1], "B": B, "tiles": {}}
        for bv in (4, 8, 16, 32, 64, 128):
            for nw in (1, 2, 4):
                gdr.BLOCK_V, gdr.NUM_WARPS = bv, nw
                o, s = ours(args, B)
                row["tiles"][f"bv{bv}_w{nw}"] = same(o, base_out) and same(s, base_state)
        gdr.BLOCK_V, gdr.NUM_WARPS = 32, 1
        try:
            from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
                fused_recurrent_gated_delta_rule_packed_decode as vdec,
            )

            qkv, a, b, A_log, dt_bias, state, slots = args
            vstate = state.clone()
            vout = torch.empty(B, 1, HV, V, device=DEV, dtype=torch.bfloat16)
            vdec(
                mixed_qkv=qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias.float(),
                scale=K**-0.5,
                initial_state=vstate,
                out=vout,
                ssm_state_indices=slots.int(),
                use_qk_l2norm_in_kernel=True,
            )
            row["vllm_out"] = same(vout[:, 0], base_out)
            row["vllm_state"] = same(vstate, base_state)
            row["vllm_out_maxabs"] = float((vout[:, 0].float() - base_out.float()).abs().max())
        except Exception as e:  # noqa: BLE001
            row["vllm_error"] = repr(e)[:300]
        rows.append(row)
        print(json.dumps(row), flush=True)
report["rows"] = rows


def bench(fn, reps=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(reps):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / reps


timing = []
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (  # noqa: E402
    fused_recurrent_gated_delta_rule_packed_decode as vdec,
)

for state_dtype in (torch.float32, torch.bfloat16):
    for B in (1, 8, 32, 128, 256):
        blocks = 513
        args = case(B, blocks, state_dtype, 5)
        qkv, a, b, A_log, dt_bias, state, slots = args
        cu = torch.arange(B + 1)
        cu_dev = cu.to(DEV)
        vout = torch.empty(B, 1, HV, V, device=DEV, dtype=torch.bfloat16)
        dtf = dt_bias.float()
        t_op = bench(lambda: ours(args, B))
        t_launch = bench(
            lambda: gdr.launch_gated_delta_rule_recurrent(
                qkv, a, b, A_log, dtf, state, slots, cu_dev, num_k_heads=H, scale=K**-0.5, use_qk_l2norm=True
            )
        )
        t_v = bench(
            lambda: vdec(
                mixed_qkv=qkv, a=a, b=b, A_log=A_log, dt_bias=dtf, scale=K**-0.5, initial_state=state,
                out=vout, ssm_state_indices=slots.int(), use_qk_l2norm_in_kernel=True,
            )
        )
        r = {"state": str(state_dtype).split(".")[-1], "B": B, "blocks": blocks, "op_ms": t_op,
             "launch_ms": t_launch, "vllm_ms": t_v}
        timing.append(r)
        print(json.dumps(r), flush=True)
report["timing"] = timing
json.dump(report, open(out_path, "w"), indent=1)
