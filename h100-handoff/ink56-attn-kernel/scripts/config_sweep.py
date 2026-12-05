# SPDX-License-Identifier: Apache-2.0
"""AK4: launch-config candidates for this GPU architecture (performance only).

For each candidate, LAUNCH_CONFIGS[<this arch>] (and BLOCK_M for the forward candidate
"bm128") is set in-process, the kernels recompile, and the minimum kernel time per call is
measured with torch.profiler.  Every candidate's result is compared with the default
config's: the forward output (max abs, bitwise) and, for dq / dk/dv candidates, the four
input gradients (max relative L2, bitwise).  Different configs may change bits; within one
config all call modes stay bitwise equal, which AK1 checks for the default.  The SM90
backward configs used up to handoff 659b4842f, dq (8, 3) and dk/dv (4, 1), are among the
candidates, so their rows show whether the new default changed the gradient bits.
Writes one JSON file.
"""

import json
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from rl_engine.backends.shared.triton.attention import inkling2_attention as K

HQ, HKV, D, E = 24, 8, 128, 1024
FWD = [(4, 2), (8, 2), (4, 3), (8, 1), "bm128"]
DQ = [(8, 3), (8, 2), (4, 2), (4, 1)]
DKV = [(4, 1), (8, 1), (4, 2), (8, 2)]
PREVIOUS_SM90 = {"dq": (8, 3), "dkv": (4, 1)}


def inputs(lengths, seed=0):
    gen = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    q = (torch.randn(total, HQ, D, generator=gen) * 2).bfloat16().cuda()
    k = (torch.randn(total, HKV, D, generator=gen) * 2).bfloat16().cuda()
    v = torch.randn(total, HKV, D, generator=gen).bfloat16().cuda()
    rel = (torch.randn(total, HQ, E, generator=gen) * 0.5).bfloat16().cuda()
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32).cuda()
    return q, k, v, rel, cu


def kernel_min(fn, name, n=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    times = [e.device_time / 1000 for e in prof.events() if name in e.name]
    return min(times) if times else None


def main(out_path):
    arch = torch.cuda.get_device_capability()[0]
    default = dict(K.LAUNCH_CONFIGS.get(arch, K.LAUNCH_CONFIGS[K._DEFAULT_ARCH]))
    K.LAUNCH_CONFIGS[arch] = dict(default)
    cases = {"6144": [6144], "13k": [6144, 4096, 2048, 1024]}
    data = {c: inputs(l) for c, l in cases.items()}
    results = {
        "gpu": torch.cuda.get_device_name(),
        "arch": arch,
        "default": default,
        "previous_sm90_backward": PREVIOUS_SM90,
        "rows": [],
    }

    def run_fwd(case, window):
        q, k, v, rel, cu = data[case]
        meta = K.varlen_attention_meta(cu, q.shape[0])

        def fn():
            return K.inkling2_attention_varlen(q, k, v, rel, None, window=window, meta=meta)

        return fn

    def run_bwd(case, window):
        q, k, v, rel, cu = data[case]
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
        out, lse = K.inkling2_attention_varlen(*leaves, cu, window=window)
        g = (torch.ones_like(out), torch.ones_like(lse))

        def fn():
            torch.autograd.backward((out, lse), g, retain_graph=True)

        return leaves, fn

    def grads(case, window):
        leaves, fn = run_bwd(case, window)
        fn()
        return [t.grad.detach().clone() for t in leaves], fn

    def rel_l2(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()

    reference = {}
    grad_reference = {}
    for case in cases:
        for window in (1023, None):
            reference[(case, window)] = run_fwd(case, window)()[0].clone()
            grad_reference[(case, window)] = grads(case, window)[0]
    for kernel, cands in (("fwd", FWD), ("dq", DQ), ("dkv", DKV)):
        for cand in cands:
            K.LAUNCH_CONFIGS[arch] = dict(default)
            block_m = K.BLOCK_M
            if cand == "bm128":
                K.BLOCK_M = 128
                K.LAUNCH_CONFIGS[arch]["fwd"] = (8, 2)
            else:
                K.LAUNCH_CONFIGS[arch][kernel] = cand
            for case in cases:
                for window in (1023, None):
                    row = {
                        "kernel": kernel,
                        "config": str(cand),
                        "case": case,
                        "layer": "local" if window else "full",
                    }
                    try:
                        if kernel == "fwd":
                            fn = run_fwd(case, window)
                            out = fn()[0]
                            ref = reference[(case, window)]
                            row["max_abs_vs_default"] = (out - ref).abs().max().item()
                            row["bitwise_vs_default"] = bool(torch.equal(out, ref))
                            row["ms"] = kernel_min(fn, "fwd_kernel")
                        else:
                            got, fn = grads(case, window)
                            ref_g = grad_reference[(case, window)]
                            row["grad_rel_l2_vs_default"] = max(
                                rel_l2(a, b) for a, b in zip(got, ref_g)
                            )
                            row["grad_bitwise_vs_default"] = all(
                                torch.equal(a, b) for a, b in zip(got, ref_g)
                            )
                            row["ms"] = kernel_min(fn, f"bwd_{kernel}_kernel")
                    except Exception as exc:  # noqa: BLE001 - a failing candidate is a result
                        row["error"] = repr(exc)[:300]
                    results["rows"].append(row)
                    print(json.dumps(row), flush=True)
            K.BLOCK_M = block_m
    K.LAUNCH_CONFIGS[arch] = default
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
