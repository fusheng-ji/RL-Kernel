"""RFC #923 QW4-14: forward conv kernel config sweep at Qwen4 widths.

BLOCK_C 32-256 x 1-8 warps; each config's output is compared bitwise to the first config's.
Usage: python conv_fwd_tile_sweep.py OUT.json
"""

import json
import statistics
import sys

import torch
import triton

from rl_engine.backends.shared.triton.linear_attn import causal_conv1d as m
from rl_engine.ops.linear_attn import causal_conv1d_sequence


def t_ms(fn, n=20, reps=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / n)
    return statistics.median(out)


res = {
    "device": torch.cuda.get_device_name(),
    "torch": torch.__version__,
    "triton": triton.__version__,
}
for T in (4096, 16384):
    for C in (8192, 2048):
        x = torch.randn(T, C, device="cuda").bfloat16()
        w = (torch.randn(C, 4, device="cuda") * 0.5).bfloat16()
        st = torch.zeros(1, C, 3, device="cuda", dtype=torch.bfloat16)
        idx = torch.zeros(1, dtype=torch.int64, device="cuda")
        cu = torch.tensor([0, T], device="cuda")
        tiles = m.build_tiles((0, T), "cuda")
        meta = m._launch_meta(x, st, w)
        y = torch.empty_like(x)
        ref = None
        row = {}
        row["op_total_ms"] = t_ms(
            lambda: causal_conv1d_sequence(x, w, st, idx, torch.tensor([0, T]))
        )
        try:
            from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

            xt = x.transpose(0, 1)
            s2 = st.clone()
            q = torch.tensor([0, T], dtype=torch.int32, device="cuda")
            i32 = idx.to(torch.int32)
            h = torch.tensor([False], device="cuda")
            row["vllm_fn_ms"] = t_ms(
                lambda: causal_conv1d_fn(
                    xt,
                    w,
                    None,
                    conv_states=s2,
                    query_start_loc=q,
                    cache_indices=i32,
                    has_initial_state=h,
                    activation="silu",
                )
            )
        except Exception as e:
            row["vllm_fn_ms"] = str(e)
        for BC in (32, 64, 128, 256):
            for nw in (1, 2, 4, 8):

                def go():
                    m._causal_conv1d_fwd_kernel[(tiles.shape[0], triton.cdiv(C, BC))](
                        x,
                        st,
                        w,
                        None,
                        y,
                        cu,
                        idx,
                        tiles,
                        x.stride(0),
                        st.stride(0),
                        st.stride(1),
                        C,
                        HAS_BIAS=False,
                        SILU=True,
                        BT=m.BLOCK_T,
                        BC=BC,
                        enable_fp_fusion=False,
                        num_warps=nw,
                        **meta,
                    )

                try:
                    ms = t_ms(go)
                except Exception as e:
                    row[f"BC{BC}_w{nw}"] = f"err {type(e).__name__}"
                    continue
                if ref is None:
                    ref = y.clone()
                row[f"BC{BC}_w{nw}"] = [round(ms, 4), bool(torch.equal(y, ref))]
        res[f"T{T}_C{C}"] = row
        print(f"T{T}_C{C}", json.dumps(row), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
