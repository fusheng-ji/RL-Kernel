# SPDX-License-Identifier: Apache-2.0
"""Markdown table of an M3 dense benchmark (jsonl) next to the B200 reference.

Usage: dense_table.py H100.jsonl B200.jsonl
"""

from __future__ import annotations

import json
import sys

COLS = [
    "fast_fwd_gpu_ms",
    "det_fwd_gpu_ms",
    "cublas_fwd_gpu_ms",
    "fast_fwd_bwd_gpu_ms",
    "det_fwd_bwd_gpu_ms",
    "cublas_fwd_bwd_gpu_ms",
    "fast_fwd_ms",
    "fast_rel_err",
    "fast_vs_det_bitwise",
]


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    return f"{value:.3g}"


def main() -> int:
    ref = {(r["layer"], r["tokens"]): r for r in map(json.loads, open(sys.argv[2]))}
    print("| layer | T | " + " | ".join(f"{c} H100 / B200" for c in COLS) + " |")
    print("|" + " --- |" * (len(COLS) + 2))
    for row in map(json.loads, open(sys.argv[1])):
        b = ref.get((row["layer"], row["tokens"]), {})
        cells = [f"{fmt(row.get(c))} / {fmt(b.get(c))}" for c in COLS]
        print(f"| {row['layer']} | {row['tokens']} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
