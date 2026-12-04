# SPDX-License-Identifier: Apache-2.0
"""Markdown table of an M3 bench.json next to the B200 reference.

Usage: bench_table.py H100_bench.json B200_bench.json
"""

from __future__ import annotations

import json
import sys

KEYS = [
    "triton_fwd_ms",
    "torch_fwd_ms",
    "scalar_c_fwd_ms",
    "triton_fwd_bwd_ms",
    "torch_fwd_bwd_ms",
    "scalar_c_fwd_bwd_ms",
    "triton_gate_up_act_ms",
    "torch_gate_up_gemm_ms",
    "sglang_gate_up_gemm_ms",
    "triton_down_ms",
    "torch_down_gemm_ms",
    "sglang_down_gemm_ms",
    "triton_bwd_gemms_ms",
    "torch_bwd_gemms_ms",
    "triton_router_fwd_ms",
    "torch_router_fwd_ms",
    "triton_router_fwd_bwd_ms",
    "torch_fp32_router_fwd_bwd_ms",
    "torch_hi_mid_router_fwd_bwd_ms",
    "torch_hi_mid_lo_router_fwd_bwd_ms",
    "triton_vs_torch_bitwise",
    "sglang_vs_torch_gate_up_bitwise",
]


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    return f"{value:.3f}"


def main() -> int:
    h100 = json.load(open(sys.argv[1]))
    b200 = {r["case"]: r for r in json.load(open(sys.argv[2]))["results"]}
    print(f"H100: {h100['meta']}\n")
    for row in h100["results"]:
        ref = b200.get(row["case"], {})
        print(f"### {row['case']}\n\n| metric | H100 | B200 (reference) |\n| --- | --- | --- |")
        for key in KEYS:
            if key in row or key in ref:
                print(f"| {key} | {fmt(row.get(key))} | {fmt(ref.get(key))} |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
