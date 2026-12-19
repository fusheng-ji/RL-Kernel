"""Latency, peak memory and accuracy of the FP8 DiT linear against BF16:
``python bench.py [out.json]``.

G7 step 3: latency, peak memory and accuracy of the FP8 DiT linear against BF16.

Arms per shape and token count: torch BF16 linear, FP8 block-scaled (CUDA quantizer +
DeepGEMM), FP8 per-tensor (same GEMM, one scale for the batch). Accuracy is measured
against an FP64 evaluation of the unquantized BF16 operands, so BF16 and FP8 are judged by
the same yardstick; the FP32 reference row is the same matmul in FP32.
"""

import json
import sys
import time

import torch

from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import Fp8DitLinear
from rl_engine.kernels.ops.cuda.quant import fp8_group_quant_cuda, fp8_group_quant_replay_cuda
from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import per_tensor_scales

dev = torch.device("cuda")
SHAPES = {
    "to_q": (7168, 5376),
    "to_out": (5376, 7168),
    "ff_up": (28672, 5376),
    "ff_down": (5376, 14336),
}
ROWS = [1024, 4608]
WARMUP, REPEAT = 5, 20


def timed(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.max_memory_allocated()
    t0 = time.perf_counter()
    for _ in range(REPEAT):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3 / REPEAT
    return ms, (torch.cuda.max_memory_allocated() - base) / 2**20


def rel(got, want):
    return float((got.double() - want).norm() / want.norm())


out = {}
for name, (n, k) in SHAPES.items():
    g = torch.Generator(device=dev).manual_seed(0)
    w = torch.randn(n, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.05
    op = Fp8DitLinear.from_dense(w)
    for m in ROWS:
        x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
        exact = x.double() @ w.double().t()
        row = {}
        y_bf16 = torch.nn.functional.linear(x, w)
        row["bf16_torch"] = dict(
            zip(("ms", "mem_MiB"), timed(lambda: torch.nn.functional.linear(x, w)))
        )
        row["bf16_torch"]["rel_vs_fp64"] = rel(y_bf16, exact)
        y_f32 = x.float() @ w.float().t()
        row["fp32_torch"] = dict(zip(("ms", "mem_MiB"), timed(lambda: x.float() @ w.float().t())))
        row["fp32_torch"]["rel_vs_fp64"] = rel(y_f32, exact)

        def fp8_group():
            q, s = fp8_group_quant_cuda(x)
            return op.forward_quantized(q, s)

        row["fp8_group"] = dict(zip(("ms", "mem_MiB"), timed(fp8_group)))
        row["fp8_group"]["rel_vs_fp64"] = rel(fp8_group(), exact)
        row["fp8_group_gemm_only"] = dict(
            zip(
                ("ms", "mem_MiB"),
                timed(lambda qs=fp8_group_quant_cuda(x): op.forward_quantized(*qs)),
            )
        )
        pts = per_tensor_scales(x)

        def fp8_tensor():
            q = fp8_group_quant_replay_cuda(x, pts)
            return op.forward_quantized(q, pts)

        row["fp8_per_tensor"] = dict(zip(("ms", "mem_MiB"), timed(fp8_tensor)))
        row["fp8_per_tensor"]["rel_vs_fp64"] = rel(fp8_tensor(), exact)
        dy = torch.randn(m, n, generator=g, device=dev, dtype=torch.bfloat16) * 0.1
        q, s = fp8_group_quant_cuda(x)
        row["fp8_backward_dx"] = dict(zip(("ms", "mem_MiB"), timed(lambda: op.backward_dx(dy))))
        row["fp8_backward_dw"] = dict(
            zip(("ms", "mem_MiB"), timed(lambda: op.backward_dw(dy, q, s)))
        )
        row["bf16_backward_dx_torch"] = dict(zip(("ms", "mem_MiB"), timed(lambda: dy @ w)))
        out[f"{name}/M{m}"] = row
        print(f"{name}/M{m} " + json.dumps(row), flush=True)
        # dropped rather than deleted: the references must go, but a module-level ``del``
        # makes the next iteration's uses look undefined to the linter
        x = exact = y_bf16 = y_f32 = dy = q = s = None
        torch.cuda.empty_cache()
    op = w = None
    torch.cuda.empty_cache()
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
