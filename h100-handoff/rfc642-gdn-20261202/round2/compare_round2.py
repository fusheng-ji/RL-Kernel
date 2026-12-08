# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Verdict for RFC #642 GDN round 2.

usage: python compare_round2.py <round2.json> <verdict.json> [<reference round2.json>]

must_hold: the run is valid (pinned SGLang, rows ran), RL-Kernel's own invariances hold, and the
#919 cell "conv bits = SGLang conv (prefill and both decode paths)" holds on this board.
reported: SGLang decode/extend recurrence flags (no claim in #919 beyond "not run"), latencies,
and every flag that differs from the reference run (B200 dry run), if one is given.
"""

import json
import sys

SGLANG_HEAD = "297e54fd105e974cdf401e5b4d20253a22c16f90"
FLAGS = (
    "eq_rlk_out",
    "eq_rlk_state",
    "batch_invariant",
    "chunk_invariant",
    "prefill_equals_decode",
    "decode_eq_rlk_out",
    "eq_sglang_decode_out",
    "eq_sglang_decode_state",
)

run = json.load(open(sys.argv[1]))
ref = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
rec, conv = run["recurrence"], run["conv"]
checks = {}


def row_ok(table, name):
    return name in table and "error" not in table[name]


def flags(row, *names):
    return all(row.get(n) is True for n in names)


checks["sglang_head_pinned"] = run.get("sglang_head") == SGLANG_HEAD
checks["sglang_from_overlay"] = run.get("sglang_file_dir") == "<SGL>/python/sglang"
for name in ("rlk_canonical", "sglang_packed_decode", "sglang_extend_triton_chunk"):
    checks[f"ran:{name}"] = row_ok(rec, name)
for name in ("rlk", "sglang_conv1d_fn+update", "sglang_conv1d_fn+fused_proj_decode"):
    checks[f"ran:{name}"] = row_ok(conv, name)
checks["rlk_recurrence_invariant"] = row_ok(rec, "rlk_canonical") and flags(
    rec["rlk_canonical"],
    "eq_rlk_out",
    "eq_rlk_state",
    "batch_invariant",
    "chunk_invariant",
    "prefill_equals_decode",
)
checks["rlk_conv_invariant"] = row_ok(conv, "rlk") and flags(
    conv["rlk"],
    "eq_rlk_out",
    "batch_invariant",
    "chunk_invariant",
    "prefill_equals_decode",
    "decode_eq_rlk_out",
)
# The #919 cell: SGLang's conv gives RL-Kernel's bits at prefill and on both decode paths.
checks["cell919_sglang_conv_prefill_eq_rlk"] = (
    row_ok(conv, "sglang_conv1d_fn+update")
    and conv["sglang_conv1d_fn+update"].get("eq_rlk_out") is True
)
checks["cell919_sglang_conv_update_decode_eq_rlk"] = (
    row_ok(conv, "sglang_conv1d_fn+update")
    and conv["sglang_conv1d_fn+update"].get("decode_eq_rlk_out") is True
)
checks["cell919_sglang_conv_fused_proj_decode_eq_rlk"] = (
    row_ok(conv, "sglang_conv1d_fn+fused_proj_decode")
    and conv["sglang_conv1d_fn+fused_proj_decode"].get("decode_eq_rlk_out") is True
)

reported = {"environment": run.get("environment"), "tree_head": run.get("tree_head"), "rows": {}}
for kind, table in (("recurrence", rec), ("conv", conv)):
    for name, row in table.items():
        reported["rows"][f"{kind}:{name}"] = (
            {"error": row["error"]}
            if "error" in row
            else {
                k: v
                for k, v in row.items()
                if k in FLAGS
                or k.startswith("ms_")
                or k.startswith("max_abs")
                or k.startswith("mismatch")
            }
        )
if ref is not None:
    diffs = {}
    for kind in ("recurrence", "conv"):
        for name, row in run[kind].items():
            other = ref.get(kind, {}).get(name)
            if other is None or "error" in row or "error" in other:
                continue
            for k in FLAGS:
                if row.get(k) != other.get(k):
                    diffs[f"{kind}:{name}:{k}"] = {"this": row.get(k), "reference": other.get(k)}
    reported["flag_diffs_vs_reference"] = diffs
    reported["reference_device"] = ref.get("environment", {}).get("device")

verdict = {"all_must_hold": all(checks.values()), "must_hold": checks, "reported": reported}
open(sys.argv[2], "w").write(json.dumps(verdict, indent=1))
print(
    json.dumps(
        {
            "all_must_hold": verdict["all_must_hold"],
            "failed": [k for k, v in checks.items() if not v],
        },
        indent=1,
    )
)
sys.exit(0 if verdict["all_must_hold"] else 1)
