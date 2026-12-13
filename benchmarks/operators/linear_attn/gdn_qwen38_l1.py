# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict GDN operator latency and memory at Qwen3.8-27B size (RFC #954 rows 18-20).

Geometry: 16 QK heads, 48 V heads, head dims 128 / 128, conv width 4, 10240
conv channels, BF16 activations, FP32 recurrent state. Cases:

* ``prefill_8192``: one sequence of 8192 tokens (L1 = prompt 1024 + response 7168);
* ``prompt_1024``: one sequence of 1024 tokens;
* ``decode_64x1``: 64 co-resident sequences, one token each.

Only the RL-Kernel (strict) operators are measured here. The native arms
(vLLM / SGLang / fla kernels) are not part of this script; see
``gdn_prior_art.py`` for the survey harness, which is written for the
Qwen3.6 geometry (32 V heads).

    python benchmarks/operators/linear_attn/gdn_qwen38_l1.py --out result.json
"""

from __future__ import annotations

import argparse
import json
import platform

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import (
    causal_conv1d_sequence,
    gated_delta_rule_recurrent,
    gdn_gates,
    gdn_qk_l2norm,
)

H, HV, K, V, W = 16, 48, 128, 128, 4
C = 2 * H * K + HV * V
DEV = "cuda"
CASES = {"prefill_8192": [8192], "prompt_1024": [1024], "decode_64x1": [1] * 64}


def _inputs(lengths):
    g = torch.Generator().manual_seed(0)
    tokens, blocks = sum(lengths), len(lengths) + 1
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    data = {
        "x": torch.randn(tokens, C, generator=g).bfloat16(),
        "w": (torch.randn(C, W, generator=g) * 0.5).bfloat16(),
        "conv_state": torch.randn(blocks, C, W - 1, generator=g).bfloat16(),
        "a": torch.randn(tokens, HV, generator=g).bfloat16(),
        "b": torch.randn(tokens, HV, generator=g).bfloat16(),
        "A_log": torch.empty(HV).uniform_(0, 2.7, generator=g),
        "dt_bias": torch.randn(HV, generator=g),
        "state": torch.randn(blocks, HV, V, K, generator=g) * 0.05,
        "slots": torch.arange(len(lengths)),
        "qk": torch.randn(tokens, H, K, generator=g).bfloat16(),
    }
    data = {k: v.to(DEV) for k, v in data.items()}
    data["cu"] = cu
    return data


def _median_ms(fn, reps):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def _peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    contract = GDNContract(H, HV, K, V, scale=K**-0.5)
    result = {
        "geometry": {"H": H, "HV": HV, "K": K, "V": V, "W": W, "C": C},
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "python": platform.python_version(),
        "cases": {},
    }
    for name, lengths in CASES.items():
        d = _inputs(lengths)
        ops = {
            "conv": lambda: causal_conv1d_sequence(
                d["x"], d["w"], d["conv_state"], d["slots"], d["cu"]
            ),
            "gates": lambda: gdn_gates(d["a"], d["b"], d["A_log"], d["dt_bias"]),
            "l2norm": lambda: gdn_qk_l2norm(d["qk"]),
            "recurrence": lambda: gated_delta_rule_recurrent(
                d["x"],
                d["a"],
                d["b"],
                d["A_log"],
                d["dt_bias"],
                d["state"],
                d["slots"],
                d["cu"],
                contract=contract,
            ),
        }
        row = {"tokens": sum(lengths), "sequences": len(lengths)}
        with torch.no_grad():
            for op, fn in ops.items():
                row[op] = {
                    "median_ms": round(_median_ms(fn, args.reps), 4),
                    "peak_extra_mib": round(_peak_mib(fn), 1),
                }
        result["cases"][name] = row
        print(name, json.dumps(row))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
