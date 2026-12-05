#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""H100 P2 gates on report.json (same gates as the B200 run). Prints PASS/FAIL per gate.

Usage: p2_gate.py <report.json> <arith v1|v2|v3>
"""
import json
import sys

r = json.load(open(sys.argv[1]))
arith = sys.argv[2]
gates = {}
for name, check in r["bitwise"]["checks"].items():
    gates[f"bitwise.{name}"] = check["bit_mismatches"] == 0
ev = r["evidence"]
gates["evidence.complete"] = ev["complete"] is True
gates["evidence.fallback_free"] = ev["fallback_free"] is True
gates["evidence.logical_visits_48"] = ev["logical_visits"] == 48
# The run used the contract's backends for this arith (no override counts as a fallback).
gates[f"evidence.kernel_arith={arith}"] = ev["kernel"].startswith(f"arith={arith};")
gates["export.routes_48x8"] = r["export"]["routes_shape"][1:] == [48, 8]
sem = r["semantic"]["strict_vs_trainer"]
gates["semantic.samples_4"] = len(r["semantic"]["per_sample"]) == 4
gates["semantic.strict_vs_trainer_mean_abs<=0.02"] = sem["mean_abs"] <= 0.02
for name, ok in gates.items():
    print(("PASS " if ok else "FAIL ") + name)
print("ALL_PASS" if all(gates.values()) else "NOT_GREEN")
print(
    "info: strict_vs_trainer", sem, "timing", r.get("timing"), "max_memory_gib", r["max_memory_gib"]
)
