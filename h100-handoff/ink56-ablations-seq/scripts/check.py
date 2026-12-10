#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pass gates of the INK-43..53 / INK-23 / INK-34 / INK-71 H100 runbook.

Usage: check.py <stage> <stage dir> <reference dir>. Prints one line per gate
and ``PASS`` or ``FAIL`` last. Gates compare the H100 with itself; B200 bits are
information only (``A7``). The probe characteristics that do not depend on
rounding (status, first drifting visit of a targeted fault) must match B200.
"""

from __future__ import annotations

import json
import os
import re
import sys


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def gate(name: str, ok: bool, detail="") -> bool:
    print(f"{name} {'ok' if ok else 'FAILED'} {detail}".rstrip())
    return ok


def arith_gate(r: dict) -> bool:
    """Every report must come from the ARITH arm this run was started with."""
    want = os.environ.get("ARITH", "")
    kid = r.get("kernel_id", "")
    return gate("kernel_id_arith", bool(want) and f"arith={want}" in kid, f"want arith={want}")


def a1(d: str, ref: str) -> bool:
    text = open(os.path.join(d, "pytest.txt")).read()
    m = re.search(r"(\d+) passed", text)
    failed = re.search(r"(\d+) (failed|error)", text)
    want = load(os.path.join(ref, "b200-gates.json"))["A1_passed"]
    return gate(
        "tests_passed",
        bool(m) and int(m.group(1)) == want and not failed,
        f"{m.group(1) if m else 0} passed, want {want}",
    )


def _status_class(row: dict) -> str:
    return "rejected" if row["status"].startswith("rejected") else row["status"]


def a2(d: str, ref: str) -> bool:
    r = load(os.path.join(d, "probes", "report.json"))
    b = load(os.path.join(ref, "b200-probes.json"))
    ok = arith_gate(r)
    ok &= gate("reference_rerun_bitwise", r["reference_rerun_bitwise"])
    ok &= gate(
        "cached_vs_full_mismatches_0",
        r["cached_vs_full_mismatches"] == 0,
        str(r["cached_vs_full_mismatches"]),
    )
    ok &= gate(
        "all_overlay_probes_covered",
        not r["overlay_probes_missing"],
        str(r["overlay_probes_missing"]),
    )
    brows = {row["id"]: row for row in b["rows"]}
    ok &= gate("same_probe_set_as_b200", set(brows) == {row["id"] for row in r["rows"]})
    for row in r["rows"]:
        want = brows.get(row["id"])
        if want is None:
            continue
        same_status = _status_class(row) == _status_class(want)
        ok &= gate(f"{row['id']} status", same_status, f"{row['status']} (B200 {want['status']})")
        if row["expected"] == "rejected":
            ok &= gate(f"{row['id']} rejected", _status_class(row) == "rejected")
        # A targeted fault that changes its own visit on B200 must change it here too.
        tb = want.get("boundaries", {}).get("first_drift_visit")
        if row["targets"] and tb in row["targets"]:
            th = row.get("boundaries", {}).get("first_drift_visit")
            ok &= gate(f"{row['id']} first_drift_visit", th == tb, f"{th} (B200 {tb})")
    return ok


def a3(d: str, ref: str) -> bool:
    r = load(os.path.join(d, "recompute.json"))
    ok = arith_gate(r)
    ok &= gate("forward_order_matches_schedule", r["forward_order_matches_schedule"])
    ok &= gate("recompute_order_matches_lifo", r["recompute_order_matches_lifo"])
    ok &= gate("recomputed_visits_48", r["recomputed_visits"] == 48, str(r["recomputed_visits"]))
    ok &= gate(
        "recomputed_partial_bitwise",
        r["recomputed_partial_differs_at"] == [],
        str(r["recomputed_partial_differs_at"]),
    )
    for key in (
        "logprob_ckpt_vs_plain_mismatches",
        "input_grad_ckpt_vs_plain_mismatches",
        "input_grad_plain_vs_plain_mismatches",
    ):
        ok &= gate(key + "_0", r[key] == 0, str(r[key]))
    return ok


def a4(d: str, ref: str) -> bool:
    r = load(os.path.join(d, "ink34.json"))
    ok = arith_gate(r)
    for chunk, row in r["chunked_prefill_and_decode_vs_full"].items():
        ok &= gate(f"chunk_{chunk}_mismatches_0", row["mismatches"] == 0, str(row["mismatches"]))
    for key in (
        "packed_vs_alone_mismatches",
        "packed_reversed_vs_alone_mismatches",
        "decode_batch_vs_alone_mismatches",
    ):
        ok &= gate(key + "_0", not any(r[key]), str(r[key]))
    for key in ("packed_unrelated_row_invariance", "decode_unrelated_row_invariance"):
        ok &= gate(key, r[key] == "pass", r[key])
    ok &= gate(
        "changed_row_does_change",
        r["packed_changed_row_mismatches"] > 0,
        str(r["packed_changed_row_mismatches"]),
    )
    return ok


def along(d: str, ref: str, length: int) -> bool:
    path = os.path.join(d, f"long-{length}.json")
    if not os.path.exists(path):
        log = open(os.path.join(d, "run.log")).read()
        oom = "OutOfMemoryError" in log or "out of memory" in log
        gate("report_written", False, "OOM: report the peak and stop" if oom else "see run.log")
        return False
    r = load(path)
    ok = arith_gate(r)
    ok &= gate("forward_full_finite", r["forward_full_finite"])
    for key in (
        "cached_vs_full_mismatches",
        "prefill_vs_full_mismatches",
        "decode_vs_full_mismatches",
    ):
        ok &= gate(key + "_0", r[key] == 0, str(r[key]))
    probe = r.get("no_log_scaling_probe")
    if length > 8192:
        ok &= gate("no_log_scaling_probe_ran", probe is not None)
    if probe is not None:
        ok &= gate(
            "no_log_scaling_unchanged_below_n_floor",
            probe["mismatches_below_n_floor"] == 0,
            str(probe["mismatches_below_n_floor"]),
        )
        ok &= gate(
            "no_log_scaling_changes_from_n_floor",
            probe["mismatches_from_n_floor"] > 0,
            f"{probe['mismatches_from_n_floor']} of {probe['rows_from_n_floor']}",
        )
    print(
        f"info forward_full_seconds {r['forward_full_seconds']} peak_gib "
        f"{r['forward_full_peak_gib']} cached_peak_gib {r['cached_peak_gib']}"
    )
    return ok


def a7(d: str, ref: str) -> bool:
    """Information only: H100 vs B200 bits and magnitudes."""
    root = os.path.dirname(d)
    try:
        h = load(os.path.join(root, "A2", "probes", "report.json"))
        b = load(os.path.join(ref, "b200-probes.json"))
        brows = {row["id"]: row for row in b["rows"]}
        for row in h["rows"]:
            want = brows.get(row["id"], {})
            lh, lb = row.get("logprob", {}), want.get("logprob", {})
            print(
                f"info {row['id']} first_drift {row.get('boundaries', {}).get('first_drift')} "
                f"(B200 {want.get('boundaries', {}).get('first_drift')}) mismatches "
                f"{lh.get('mismatches')} (B200 {lb.get('mismatches')}) max_abs "
                f"{lh.get('max_abs')} (B200 {lb.get('max_abs')})"
            )
    except (OSError, KeyError, ValueError) as exc:
        print("info probes_compare_error", type(exc).__name__, exc)
    for length in (4096, 32768):
        try:
            h = load(os.path.join(root, "A5" if length == 4096 else "A6", f"long-{length}.json"))
            b = load(os.path.join(ref, f"b200-long-{length}.json"))
            print(
                f"info long-{length} mean_logprob {h['mean_logprob']} (B200 {b['mean_logprob']})"
                f" forward_full_seconds {h['forward_full_seconds']} (B200 "
                f"{b['forward_full_seconds']}) peak_gib {h['forward_full_peak_gib']} "
                f"(B200 {b['forward_full_peak_gib']})"
            )
        except (OSError, KeyError, ValueError) as exc:
            print(f"info long-{length}_compare_error", type(exc).__name__, exc)
    return True


def main() -> None:
    stage, d, ref = sys.argv[1:4]
    fn = {
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "A4": a4,
        "A5": lambda d, r: along(d, r, 4096),
        "A6": lambda d, r: along(d, r, 32768),
        "A7": a7,
    }[stage]
    try:
        ok = fn(d, ref)
    except (OSError, KeyError, ValueError) as exc:
        print("check_error", type(exc).__name__, exc)
        ok = False
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
