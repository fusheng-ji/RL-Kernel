# SPDX-License-Identifier: Apache-2.0
"""Markdown table (median ms) from benchmark_inkling2_ws1_kernels.py JSON.

    python bench_table.py <bench.json> > bench.md
"""

from __future__ import annotations

import json
import sys


def main() -> None:
    data = json.load(open(sys.argv[1]))
    print(f"{data['device']} ({data['capability']}), torch {data['torch']}, median ms\n")
    for row, values in data["rows"].items():
        cells = ", ".join(
            f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
            for k, v in sorted(values.items())
        )
        print(f"- **{row}**: {cells}")


if __name__ == "__main__":
    main()
