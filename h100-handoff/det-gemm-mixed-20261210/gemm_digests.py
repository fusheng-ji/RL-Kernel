"""MX: sha256 (first 16 hex) and max error vs FP64 of the shared FP32 GEMM entry points.

Four shapes, the four BF16/FP32 operand pairs, three entry points: 48 outputs.
Prints one JSON object.
"""

import hashlib
import json
import sys

import torch

from rl_engine.backends.shared.triton.gemm import det_gemm

torch.backends.cuda.matmul.allow_tf32 = False
dt = {"bf16": torch.bfloat16, "fp32": torch.float32}
entries = {
    "gemm_fp32_out": lambda a, b: det_gemm._triton_gemm(a, b, output_dtype=torch.float32),
    "full_k_plain": lambda a, b: det_gemm._triton_gemm_fp32(a, b),
    "chunked": lambda a, b: det_gemm._triton_chunked_gemm_fp32(a, b),
}
out = {}
for shape in [(1, 65, 73), (33, 129, 67), (129, 5376, 73), (64, 5377, 96)]:
    m, k, n = shape
    for pair in ["bf16-bf16", "fp32-fp32", "bf16-fp32", "fp32-bf16"]:
        ad, bd = pair.split("-")
        g = torch.Generator(device="cuda").manual_seed(420 + k)
        a = torch.randn((m, k), generator=g, device="cuda").to(dt[ad])
        b = torch.randn((k, n), generator=g, device="cuda").to(dt[bd])
        ref = a.double() @ b.double()
        for name, fn in entries.items():
            y = fn(a, b)
            raw = y.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            h = hashlib.sha256(raw).hexdigest()[:16]
            out[f"{name} {shape} {pair}"] = [h, float((y.double() - ref).abs().max())]
json.dump({"torch": torch.__version__, "cases": out}, sys.stdout)
print()
