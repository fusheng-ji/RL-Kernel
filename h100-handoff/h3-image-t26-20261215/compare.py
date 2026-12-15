# SPDX-License-Identifier: Apache-2.0
"""T26 summary: part A (#894 base vs head GEMM digests per venv), part A tests, part C tests.

    python -I compare.py <OUT>
"""

import json
import os
import re
import sys

out = sys.argv[1]
summary: dict = {"gates": {}}


def load(name):
    with open(os.path.join(out, name)) as f:
        return json.load(f)


for venv in ("V", "VO"):
    base, head = load(f"digest-{venv}-base.json"), load(f"digest-{venv}-head.json")
    same = {r: base["rows"][r] == head["rows"][r] for r in base["rows"]}
    summary[venv] = {
        "torch": head["torch"],
        "triton": head["triton"],
        "capability": head["capability"],
        "checkouts_used": base["checkout"] and head["checkout"],
        "rows_equal": same,
    }
    summary["gates"][f"a_{venv}_sm90"] = head["capability"][0] == 9 and base["capability"][0] == 9
    summary["gates"][f"a_{venv}_checkouts_used"] = bool(base["checkout"] and head["checkout"])
    summary["gates"][f"a_{venv}_base_equals_head"] = all(same.values())


def pytest_line(name):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        return None, None
    text = open(path).read()
    rc = re.search(r"exit=(\d+)", text)
    tail = [ln for ln in text.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    return (int(rc.group(1)) if rc else None), (tail[-1].strip() if tail else None)


def failed(name):
    path = os.path.join(out, name)
    return sorted(
        ln.split(" - ")[0] for ln in open(path).read().splitlines() if ln.startswith("FAILED ")
    )


for venv in ("V", "VO"):
    base_f, head_f = failed(f"tests-a-{venv}-base.log"), failed(f"tests-a-{venv}-head.log")
    new_f = [f for f in head_f if "test_det_gemm_bf16_tf32_mma.py" in f]
    summary[f"tests-a-{venv}"] = {
        "base": pytest_line(f"tests-a-{venv}-base.txt")[1],
        "head": pytest_line(f"tests-a-{venv}-head.txt")[1],
        "failed_at_base": len(base_f),
        "failed_at_head": len(head_f),
    }
    # the FP32 GEMM tests fail the same way at base and head, and the new file passes
    summary["gates"][f"tests_a_{venv}_no_new_failure"] = [
        f for f in head_f if f not in new_f
    ] == base_f and not new_f
rc, line = pytest_line("tests-c.txt")
summary["tests-c.txt"] = line
summary["gates"]["tests_c_exit_0"] = rc == 0
summary["ok"] = all(summary["gates"].values())
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
for k, v in summary.items():
    print(f"{k}: {v}")
