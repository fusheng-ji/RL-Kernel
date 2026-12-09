"""Time the shared Triton RMSNorm kernels: GPU time (CUDA events) and host wall time.

python rms_time.py <out.json> [rounds]

Run from a tree on PYTHONPATH. For each shape of sum_probe.py's rmsnorm case, forward and backward:
- gpu_us: CUDA-event time of 500 back-to-back launches / 500, the median of `rounds` rounds;
- host_us: sum_probe.py's method (one call + synchronize, median of 20), the median of `rounds`
  rounds, and its spread (min, max over rounds).
Same inputs as sum_probe.py (CPU-drawn, fixed seeds). Standard torch + triton only.
"""

import json
import statistics
import sys
import time

import torch
import triton

from rl_engine.backends.shared.triton.norm import rmsnorm as rn

out_path = sys.argv[1]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 7


def gen(seed, *shape, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float32).to(dtype)


def host_once(fn, repeats=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return statistics.median(t) * 1e6


def gpu_once(fn, n=500):
    for _ in range(20):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / n


res = {
    "triton": triton.__version__,
    "torch": torch.__version__,
    "device": torch.cuda.get_device_name(),
    "rounds": rounds,
    "cases": {},
}
for name, hdim, dtype in (
    ("h4096_bf16", 4096, torch.bfloat16),
    ("h5120_bf16", 5120, torch.bfloat16),
    ("h4096_f32", 4096, torch.float32),
    ("h1536_f32", 1536, torch.float32),
):
    x = gen(11, 256, hdim, dtype=dtype).cuda()
    w = (1.0 + 0.1 * gen(12, hdim)).to(dtype).cuda()
    dy = gen(13, 256, hdim, dtype=dtype).cuda()
    y, rstd = rn.rmsnorm_triton_forward_with_rstd(x, w, 1e-6)
    fns = {
        "fwd": lambda: rn.rmsnorm_triton_forward_with_rstd(x, w, 1e-6),
        "bwd": lambda: rn.rmsnorm_triton_backward_rows(dy, x, w, rstd),
    }
    for d, fn in fns.items():
        g = [gpu_once(fn) for _ in range(rounds)]
        h = [host_once(fn) for _ in range(rounds)]
        res["cases"][f"{name}/{d}"] = {
            "gpu_us": round(statistics.median(g), 3),
            "gpu_us_min_max": [round(min(g), 3), round(max(g), 3)],
            "host_us": round(statistics.median(h), 2),
            "host_us_min_max": [round(min(h), 2), round(max(h), 2)],
        }
with open(out_path, "w") as f:
    json.dump(res, f, indent=1)
for k, v in res["cases"].items():
    print(
        f"{k:16s} gpu {v['gpu_us']:7.2f} us {v['gpu_us_min_max']}  "
        f"host {v['host_us']:6.1f} us {v['host_us_min_max']}"
    )
