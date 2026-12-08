"""Can torch._grouped_mm / torch.mm replace the lm_head_tc backward GEMMs? Bits, BI, dtype support."""
import json, sys
import torch
from rl_engine.backends.shared.triton.moe import inkling2_moe as _moe

torch.manual_seed(0)
H, CW = 2304, 4 * ((201024 + 63) // 64)
dev = "cuda"
res = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0), "chunk_cols": CW}
W = (torch.randn(CW, H, device=dev) * 0.02).bfloat16()
T = 4096
STRIDE = (CW + 15) // 16 * 16  # as lm_head_backward: padded row stride, view of the first CW columns
_GB = torch.zeros(T, STRIDE, device=dev, dtype=torch.bfloat16)
_GB[:, :CW] = (torch.randn(T, CW, device=dev) * 1e-3).bfloat16()
G = _GB[:, :CW]
X = torch.randn(T, H, device=dev).bfloat16()
i32 = lambda n: torch.tensor([n], device=dev, dtype=torch.int32)  # noqa: E731

dh = {
    "ours_grouped_gemm": lambda g: _moe.grouped_gemm(g, W.unsqueeze(0), None, g.shape[0], weight_layout="kn",
                                                      out_dtype=torch.float32),
    "torch._grouped_mm_fp32": lambda g: torch._grouped_mm(g, W.unsqueeze(0), offs=i32(g.shape[0]),
                                                          out_dtype=torch.float32),
    "torch._grouped_mm_bf16": lambda g: torch._grouped_mm(g, W.unsqueeze(0), offs=i32(g.shape[0])).float(),
    "torch.mm_fp32": lambda g: torch.mm(g, W, out_dtype=torch.float32),
}
dw = {
    "ours_grouped_wgrad_bf16": lambda: _moe.grouped_wgrad(G, X, None, out_dtype=torch.bfloat16)[0],
    "torch._grouped_mm_bf16": lambda: torch._grouped_mm(G.t(), X, offs=i32(T))[0],
    "torch.mm_bf16": lambda: torch.mm(G.t(), X),
    "torch.mm_fp32_then_bf16": lambda: torch.mm(G.t(), X, out_dtype=torch.float32).bfloat16(),
}
out = {}
full = {}
for name, fn in dh.items():
    try:
        f = fn(G); full[name] = f
        bi = 0.0
        for n in (1, 7, 64, 1000):
            bi = max(bi, float((fn(G[:n]) - f[:n]).abs().max()))
        for r in (0, T // 2, T - 1):
            bi = max(bi, float((fn(G[r:r + 1]) - f[r:r + 1]).abs().max()))
        out[f"dH {name}"] = {"batch_variance_max_abs": bi}
    except Exception as e:  # noqa: BLE001
        out[f"dH {name}"] = f"ERROR {type(e).__name__}: {str(e)[:600]}"
print(json.dumps(out, indent=1), flush=True)
for name, f in full.items():
    if "ours_grouped_gemm" in full and name != "ours_grouped_gemm" and isinstance(out.get(f"dH {name}"), dict):
        out[f"dH {name}"]["bitwise_eq_ours"] = bool(torch.equal(f, full["ours_grouped_gemm"]))
        out[f"dH {name}"]["max_abs_vs_ours"] = float((f - full["ours_grouped_gemm"]).abs().max())
ref = None
for name, fn in dw.items():
    try:
        a, b = fn(), fn()
        rec = {"run_to_run_bitwise": bool(torch.equal(a, b))}
        if ref is None:
            ref = a
        else:
            rec["bitwise_eq_ours"] = bool(torch.equal(a, ref))
            rec["max_abs_vs_ours"] = float((a.float() - ref.float()).abs().max())
        g64 = (G.double().t() @ X.double())
        rec["max_abs_vs_fp64"] = float((a.double() - g64).abs().max())
        out[f"dW {name}"] = rec
    except Exception as e:  # noqa: BLE001
        out[f"dW {name}"] = f"ERROR {type(e).__name__}: {str(e)[:600]}"
res["results"] = out
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
