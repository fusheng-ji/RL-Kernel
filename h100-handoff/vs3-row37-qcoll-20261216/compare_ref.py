# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare an H100 row 37 report with the B200 reference.

Bytes and collective counts do not depend on the GPU architecture: they must match exactly.
Drift (rel. L2, max abs) is architecture specific: printed side by side, never compared for
equality. Digests are never compared across architectures.

    python compare_ref.py H100.json b200_reference/row37_b200.json
"""

import json
import sys


def main(h_path: str, b_path: str) -> int:
    h, b = (json.load(open(p)) for p in (h_path, b_path))
    bad = 0
    print(f"H100 gated_pass={h['gated_pass']} reproducible={h['reproducible']} env={h['env']}")
    for tp, layers in h["results"]["tp"].items():
        for layer, cell in layers.items():
            ref = b["results"]["tp"].get(tp, {}).get(layer)
            if ref is None:
                print(f"TP{tp} {layer}: no B200 reference (TP not run there)")
                continue
            for arm, row in cell["arms"].items():
                rrow = ref["arms"][arm]
                if "collectives" not in row:
                    continue
                same = (
                    row["collectives"]["calls"] == rrow["collectives"]["calls"]
                    and row["collectives"]["recv_bytes"] == rrow["collectives"]["recv_bytes"]
                )
                same &= (
                    cell["strict"]["collectives"]["calls"] == ref["strict"]["collectives"]["calls"]
                )
                bad += not same
                v, rv = row["drift"]["video"], rrow["drift"]["video"]
                print(
                    f"TP{tp} {layer} {arm:<20} bytes/counts equal B200: {same}  "
                    f"video rel_l2 H100 {v['rel_l2']:.3e} vs B200 {rv['rel_l2']:.3e}  "
                    f"max_abs {v['max_abs']:.3g} vs {rv['max_abs']:.3g}"
                )
    print("bytes/counts mismatches:", bad)
    return 1 if bad or not h["gated_pass"] or not h["reproducible"] else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
