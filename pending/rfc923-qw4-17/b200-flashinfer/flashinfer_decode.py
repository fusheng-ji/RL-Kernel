"""QW4-17 prior art: FlashInfer GDN decode vs RL-Kernel gated_delta_rule_decode_ at Qwen4 geometry.

Bits (output, state) vs ours, batch invariance (row alone vs in a batch of 64), and timing.
FP32 state: per-batch-state path (the pool path needs BF16 state). BF16 state: pool + indices path.
"""

import json
import sys
import traceback

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import gated_delta_rule_decode_

H, HV, K, V = 16, 32, 128, 128
DEV = "cuda"
SCALE = K**-0.5
C = GDNContract(H, HV, K, V, scale=SCALE, use_qk_l2norm=True)
out_path = sys.argv[1]
import flashinfer  # noqa: E402
from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose as fi_dec  # noqa: E402

report = {
    "device": torch.cuda.get_device_name(),
    "cap": list(torch.cuda.get_device_capability()),
    "flashinfer": flashinfer.__version__,
    "rows": [],
    "timing": [],
}


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def same(a, b):
    return bool(a.shape == b.shape and torch.equal(bits(a), bits(b)))


def frac_equal(a, b):
    return float((bits(a) == bits(b)).float().mean())


def case(B, blocks, sd, seed):
    g = torch.Generator().manual_seed(seed)
    qkv = torch.randn(B, 2 * H * K + HV * V, generator=g).bfloat16()
    a = torch.randn(B, HV, generator=g).bfloat16()
    b = torch.randn(B, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(HV, generator=g)
    bank = (torch.randn(blocks, HV, V, K, generator=g) * 0.1).to(sd)
    slots = 1 + torch.randperm(blocks - 1, generator=g)[:B]
    return [t.to(DEV) for t in (qkv, a, b, A_log, dt_bias, bank, slots)]


def ours(args, bank):
    qkv, a, b, A_log, dt_bias, _, slots = args
    with torch.no_grad():
        return gated_delta_rule_decode_(qkv, a, b, A_log, dt_bias, bank, slots, contract=C)


def split(qkv):
    B = qkv.shape[0]
    q, k, v = qkv.split([H * K, H * K, HV * V], dim=-1)
    return (
        q.reshape(B, 1, H, K).contiguous(),
        k.reshape(B, 1, H, K).contiguous(),
        v.reshape(B, 1, HV, V).contiguous(),
    )


def fi(args, bank, backend):
    """Returns output [B,HV,V]; updates bank in place."""
    qkv, a, b, A_log, dt_bias, _, slots = args
    B = qkv.shape[0]
    q, k, v = split(qkv)
    a3, b3 = a.reshape(B, 1, HV), b.reshape(B, 1, HV)
    if bank.dtype == torch.float32:
        st = bank[slots].contiguous()
        o, st = fi_dec(q, k, v, st, A_log, a3, dt_bias, b3, scale=SCALE, use_qk_l2norm=True, backend=backend)
        bank[slots] = st
    else:
        o, _ = fi_dec(
            q, k, v, None, A_log, a3, dt_bias, b3, scale=SCALE, use_qk_l2norm=True,
            initial_state=bank, initial_state_indices=slots.int(), backend=backend,
        )
    return o.reshape(B, HV, V)


for sd in (torch.float32, torch.bfloat16):
    for backend in ("auto", "flashinfer"):
        for B in (1, 8, 64):
            row = {"state": str(sd).split(".")[-1], "backend": backend, "B": B}
            try:
                args = case(B, B + 3, sd, 40 + B)
                bank = args[5]
                ref_bank = bank.clone()
                ref_out = ours(args, ref_bank)
                fi_bank = bank.clone()
                fi_out = fi(args, fi_bank, backend)
                row["out_bitwise"] = same(fi_out, ref_out)
                row["state_bitwise"] = same(fi_bank, ref_bank)
                row["out_bits_equal_frac"] = frac_equal(fi_out, ref_out)
                row["out_max_abs"] = float((fi_out.float() - ref_out.float()).abs().max())
                d = (fi_bank.float() - ref_bank.float()).norm() / ref_bank.float().norm()
                row["state_rel"] = float(d)
                # repeat
                fi_bank2 = bank.clone()
                fi_out2 = fi(args, fi_bank2, backend)
                row["repeat_bitwise"] = same(fi_out2, fi_out) and same(fi_bank2, fi_bank)
                if B > 1:
                    ok = True
                    for r in (0, B - 1):
                        sub = [t[r : r + 1] for t in args[:3]] + args[3:5] + [None, args[6][r : r + 1]]
                        alone = bank.clone()
                        o1 = fi(sub, alone, backend)
                        ok &= same(o1[0], fi_out[r]) and same(alone[args[6][r]], fi_bank[args[6][r]])
                    row["batch_invariant"] = ok
            except Exception:  # noqa: BLE001
                row["error"] = traceback.format_exc()[-600:]
            report["rows"].append(row)
            print(json.dumps(row), flush=True)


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


for sd in (torch.float32, torch.bfloat16):
    for B in (1, 32, 256):
        args = case(B, 513, sd, 5)
        bank = args[5]
        r = {"state": str(sd).split(".")[-1], "B": B, "blocks": 513}
        r["ours_ms"] = bench(lambda: ours(args, bank))
        try:
            r["flashinfer_ms"] = bench(lambda: fi(args, bank, "auto"))
        except Exception as e:  # noqa: BLE001
            r["flashinfer_error"] = repr(e)[:300]
        report["timing"].append(r)
        print(json.dumps(r), flush=True)

json.dump(report, open(out_path, "w"), indent=1)
