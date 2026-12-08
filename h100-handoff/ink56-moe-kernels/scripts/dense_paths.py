# SPDX-License-Identifier: Apache-2.0
"""r3: which GEMM the dense BF16 forward / dX run on, their bits, and their cost.

``check`` (M1): on the visible GPU, count ``torch._grouped_mm`` calls during a
``fast_linear`` forward + backward and during a small MoE forward + backward,
then compare ``fast_linear`` outputs and gradients bitwise across three paths:
shipped (the model's dispatch), grouped_mm (forced ``torch._grouped_mm`` for
BF16 forward/dX) and triton (forced Triton).  Last line:
``DISPATCH_OK arch=sm_<cc> dense=<path>`` or ``DISPATCH_FAIL ...``.
Expected: SM90 -> dense=triton, SM100 -> dense=grouped_mm; the MoE experts
use ``torch._grouped_mm`` on both; all paths bitwise equal.

``time`` (M3, idle GPU): for the 8 BF16 dense layers at 1024/4096/16384 rows,
per path: eager autograd forward + backward (CUDA events, median) and the
direct forward + dX + dW replayed from a CUDA graph (GPU time only).
``g/t`` in the table = grouped_mm / triton.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from unittest import mock

import torch

from benchmarks.operators.gemm.benchmark_inkling2_fast_linear import _graph_time, _time
from rl_engine.models.inkling2 import dense_linear as dl
from rl_engine.models.inkling2 import moe_triton as moe

BF16 = torch.bfloat16
DENSE = [
    ("wq", 2304, 3072),
    ("wk", 2304, 1024),
    ("wr", 2304, 384),
    ("sink", 2304, 24),
    ("sconv_proj", 2304, 32),
    ("wo", 3072, 2304),
    ("ctrl_down", 4608, 64),
    ("ctrl_gain", 64, 2304),
]
PATHS = ("shipped", "grouped_mm", "triton")


def _path(name: str):
    if name == "shipped":
        return contextlib.nullcontext()
    use = dl._grouped_mm_supports if name == "grouped_mm" else (lambda *t: False)
    return mock.patch.object(dl, "_use_grouped_mm", use)


def _inputs(k: int, n: int, rows: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, k, device="cuda", generator=gen) * 0.5).bfloat16()
    w = (torch.randn(n, k, device="cuda", generator=gen) / k**0.5).bfloat16()
    dy = torch.randn(rows, n, device="cuda", generator=gen).bfloat16()
    return x, w, dy


def _fwd_bwd(x, w, dy):
    xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
    y = dl.fast_linear(xg, wg)
    y.backward(dy)
    return y.detach(), xg.grad, wg.grad


class _Spy:
    def __init__(self):
        self.calls = 0
        self.real = torch._grouped_mm

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.real(*args, **kwargs)


def check() -> int:
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    want = "grouped_mm" if major >= 10 else "triton"
    print(json.dumps({"device": torch.cuda.get_device_name(), "arch": arch}))
    print(json.dumps({"FAST_LINEAR_KERNEL_ID": dl.FAST_LINEAR_KERNEL_ID}))
    print(json.dumps({"MOE_ARITHMETIC_CONTRACT_tail": moe.ARITHMETIC_CONTRACT[-60:]}))
    problems = []
    if "+bf16-fwd-dx[sm100]=torch._grouped_mm" not in dl.FAST_LINEAR_KERNEL_ID:
        problems.append("kernel_id")

    spy = _Spy()
    with mock.patch.object(torch, "_grouped_mm", spy):
        x, w, dy = _inputs(2304, 3072, 4096, seed=1)
        _fwd_bwd(x, w, dy)
        torch.cuda.synchronize()
        dense_calls = spy.calls
        spy.calls = 0
        gen = torch.Generator(device="cuda").manual_seed(2)
        tokens, experts, f, d, top_k = 256, 128, 1152, 2304, 8
        hidden = (torch.randn(tokens, d, device="cuda", generator=gen) * 0.5).bfloat16()
        hidden.requires_grad_()
        w13 = (torch.randn(experts, 2, f, d, device="cuda", generator=gen) * 0.02).bfloat16()
        w2 = (torch.randn(experts, d, f, device="cuda", generator=gen) * 0.02).bfloat16()
        w13.requires_grad_()
        w2.requires_grad_()
        ids = torch.rand(tokens, experts, device="cuda", generator=gen).topk(top_k, -1).indices
        plan = moe.plan_routes(ids, experts)
        out, _ = moe.routed_expert_mlp(hidden, ids, w13, w2, plan=plan)
        out.backward(torch.randn(plan.num_rows, d, device="cuda", generator=gen).bfloat16())
        torch.cuda.synchronize()
        moe_calls = spy.calls
    dense_path = "grouped_mm" if dense_calls else "triton"
    print(json.dumps({"dense_grouped_mm_calls": dense_calls, "dense_path": dense_path}))
    print(json.dumps({"moe_grouped_mm_calls": moe_calls}))
    if dense_path != want:
        problems.append(f"dense_path={dense_path},want={want}")
    if moe_calls == 0:
        problems.append("moe_not_on_grouped_mm")

    for name, k, n in DENSE:
        for rows in (1, 513, 5000):
            x, w, dy = _inputs(k, n, rows, seed=3)
            results = {}
            for p in PATHS:
                with _path(p):
                    results[p] = _fwd_bwd(x, w, dy)
            same = {
                p: all(torch.equal(a, b) for a, b in zip(results[p], results["triton"]))
                for p in PATHS
            }
            print(json.dumps({"layer": name, "rows": rows, "bitwise_vs_triton": same}))
            if not all(same.values()):
                problems.append(f"bits:{name}:{rows}")
    if problems:
        print(f"DISPATCH_FAIL arch={arch} dense={dense_path} " + " ".join(problems))
        return 1
    print(f"DISPATCH_OK arch={arch} dense={dense_path} moe=grouped_mm bits=identical")
    return 0


def time_paths(out_path: str, iters: int) -> int:
    rows = []
    for name, k, n in DENSE:
        for tokens in (1024, 4096, 16384):
            x, w, dy = _inputs(k, n, tokens, seed=4)
            xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
            row = {"layer": name, "tokens": tokens, "k": k, "n": n}
            for p in PATHS:
                with _path(p):

                    def eager():
                        xg.grad = wg.grad = None
                        dl.fast_linear(xg, wg).backward(dy)

                    def direct():
                        dl._forward(x, w, BF16)
                        dl._input_grad(dy, w, BF16)
                        dl._weight_grad(dy, x, BF16)

                    row[f"{p}_eager_ms"] = _time(eager, iters)
                    row[f"{p}_gpu_ms"] = _graph_time(direct, iters)
            rows.append(row)
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    paths = " / ".join(PATHS)
    print(f"| layer | T | GPU ms {paths} | g/t | eager ms {paths} | g/t |")
    print("| --- | ---: | --- | ---: | --- | ---: |")

    def r(row, kind):
        a, b = row[f"grouped_mm_{kind}_ms"], row[f"triton_{kind}_ms"]
        return f"{a / b:.2f}" if a and b else "-"

    for row in rows:
        g = " / ".join(f"{row[f'{p}_gpu_ms']:.3f}" if row[f"{p}_gpu_ms"] else "-" for p in PATHS)
        e = " / ".join(f"{row[f'{p}_eager_ms']:.3f}" for p in PATHS)
        ratios = r(row, "gpu"), r(row, "eager")
        print(f"| {row['layer']} | {row['tokens']} | {g} | {ratios[0]} | {e} | {ratios[1]} |")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "time"))
    parser.add_argument("--out", default="dense_paths.jsonl")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    return check() if args.mode == "check" else time_paths(args.out, args.iters)


if __name__ == "__main__":
    sys.exit(main())
