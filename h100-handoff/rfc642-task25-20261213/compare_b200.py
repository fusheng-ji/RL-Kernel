# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare a Task 25 evidence report with the B200 reference. Prints a verdict JSON.

``all_must_hold`` is the H100 report's own flag. Everything else is reported, not gated:
differing must-hold flags, the tensor sha256 values that did or did not carry over from
B200, and the timing ratio.
"""

import json
import sys


def flags(node, path=""):
    out = {}
    if isinstance(node, dict):
        for key, val in node.items():
            sub = f"{path}/{key}"
            if isinstance(val, bool):
                out[sub] = val
            else:
                out.update(flags(val, sub))
    elif isinstance(node, list):
        for i, val in enumerate(node):
            out.update(flags(val, f"{path}[{i}]"))
    return out


def main(new_path, ref_path):
    new, ref = json.load(open(new_path)), json.load(open(ref_path))
    nf, rf = flags(new), flags(ref)
    diffs = {k: [rf[k], nf.get(k)] for k in rf if nf.get(k) != rf[k]}
    shas = {}
    for key in ("grad_sha256",):
        for name, value in new["determinism"][key].items():
            shas[name] = value == ref["determinism"][key][name]
    shas["out"] = new["determinism"]["out_sha256"] == ref["determinism"]["out_sha256"]
    shas["bank"] = new["determinism"]["bank_sha256"] == ref["determinism"]["bank_sha256"]
    perf = {}
    for shape, row in new.get("perf", {}).items():
        base = ref.get("perf", {}).get(shape, {})
        perf[shape] = {k: [base.get(k), v] for k, v in row.items() if k.endswith(("_ms_C32", "forward_ms"))}
    json.dump(
        {
            "all_must_hold": new["all_must_hold"],
            "device": new["env"]["device"],
            "reference_device": ref["env"]["device"],
            "flag_diffs_vs_reference": diffs,
            "tensor_bits_equal_to_reference": shas,
            "perf_ms_reference_vs_this": perf,
        },
        sys.stdout,
        indent=2,
    )
    print()


if __name__ == "__main__":
    main(*sys.argv[1:3])
