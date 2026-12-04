# SPDX-License-Identifier: Apache-2.0
"""K4: run the committed benchmark, then record peak memory and a table.

Wraps ``benchmarks/benchmark_inkling2_strict_ops.py`` unchanged and adds the
peak allocated memory of the whole run to the JSON, then writes a Markdown
table (median ms, reference vs strict, and Miles' native expression where it
differs from the reference).

    python run_bench.py --tokens 1 64 4096 16384 --out bench.json --md bench.md
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

import benchmarks.benchmark_inkling2_strict_ops as bench


def table(results: list[dict]) -> str:
    lines = [
        "| op | tokens | ref fwd | native fwd | strict fwd | fwd speedup |"
        " ref fwd+bwd | strict fwd+bwd | fwd+bwd speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        native = f"{r['native_fwd_ms']:.3f}" if "native_fwd_ms" in r else "-"
        lines.append(
            f"| {r['op']} | {r['tokens']} | {r['ref_fwd_ms']:.3f} | {native} |"
            f" {r['strict_fwd_ms']:.3f} | {r['fwd_speedup']:.1f}x | {r['ref_fwd_bwd_ms']:.3f} |"
            f" {r['strict_fwd_bwd_ms']:.3f} | {r['fwd_bwd_speedup']:.1f}x |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 4096, 16384])
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()
    torch.cuda.reset_peak_memory_stats()
    sys.argv = ["benchmark", "--tokens", *map(str, args.tokens), "--out", args.out]
    bench.main()
    with open(args.out) as f:
        data = json.load(f)
    data["meta"]["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    data["meta"]["capability"] = list(torch.cuda.get_device_capability())
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
    with open(args.md, "w") as f:
        f.write(f"device {data['meta']['device']}, median ms\n\n")
        f.write(table(data["results"]))
    print(f"peak allocated {data['meta']['peak_allocated_gib']:.1f} GiB")


if __name__ == "__main__":
    main()
