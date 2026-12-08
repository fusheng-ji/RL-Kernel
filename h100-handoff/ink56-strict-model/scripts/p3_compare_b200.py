#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""H100 P3 (CPU, information only): H100 vs B200 selected-logprob bits and routes.

Not a gate: different GPUs may round differently. Prints how many of the 300
logprob bit patterns, 48 route hashes and 48 visit hashes are identical.
Usage: p3_compare_b200.py <b200-export.json> <h100 export.json> <out.json>
"""
import json
import sys

b200, h100 = (json.load(open(p)) for p in sys.argv[1:3])
assert b200["token_ids"] == h100["token_ids"], "different inputs"
same = sum(a == b for a, b in zip(b200["logprob_bits"], h100["logprob_bits"], strict=True))
routes = [j for j, (a, b) in enumerate(zip(b200["route_hashes"], h100["route_hashes"])) if a != b]
visits = [j for j, (a, b) in enumerate(zip(b200["visit_hashes"], h100["visit_hashes"])) if a != b]
result = {
    "tokens": len(b200["logprob_bits"]),
    "logprob_bits_equal": same,
    "route_visits_differing": routes,
    "first_partial_visit_differing": visits[0] if visits else None,
    "visit_hashes_differing": len(visits),
    "b200_kernel_id": b200["kernel_id"],
    "h100_kernel_id": h100["kernel_id"],
}
json.dump(result, open(sys.argv[3], "w"), indent=1)
print(json.dumps(result, indent=1))
