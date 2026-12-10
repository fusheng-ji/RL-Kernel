"""MX summary: gates and reported numbers for PR #1074 on one GPU. Usage: summary.py <OUT>.

Gates (summary.json "ok"):
  head_tests_<venv>       test_det_gemm_fp32.py passes at the head (exit 0) in both venvs
  same_dtype_bytes_<venv> BF16/BF16 and FP32/FP32 outputs equal the base's, 24 of 24, both venvs
  mixed_bytes_214         mixed-pair outputs equal the base's under torch 2.14, 24 of 24
Reported: the base's test result, mixed pairs head vs base under torch 2.13, the worst error
per pair group, torch 2.13 vs 2.14 bytes per group, and the dot instructions in the compiled PTX.
"""

import json
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
SAME = ("bf16-bf16", "fp32-fp32")
GROUPS = ("bf16-bf16", "fp32-fp32", "bf16-fp32", "fp32-bf16")


def load(tag, tree):
    path = out / f"digests-{tag}-{tree}.json"
    try:
        return json.loads(path.read_text())["cases"]
    except (OSError, ValueError, KeyError):
        return None


def tests(tag, tree):
    path = out / f"pytest-{tag}-{tree}.txt"
    text = path.read_text() if path.exists() else ""
    tail = [line for line in text.splitlines() if re.search(r"\d+ (passed|failed)", line)]
    return tail[-1].strip("= ") if tail else "missing"


def exit_ok(name):
    text = (out / "exits.txt").read_text() if (out / "exits.txt").exists() else ""
    return f"{name} exit=0" in text


def equal(a, b, keys):
    return sum(a[k][0] == b[k][0] for k in keys), len(keys)


report = {"gates": {}, "reported": {}}
for tag in ("213", "214"):
    head, base = load(tag, "head"), load(tag, "base")
    report["gates"][f"head_tests_{tag}"] = exit_ok(f"pytest-{tag}-head")
    report["reported"][f"tests_{tag}"] = {"head": tests(tag, "head"), "base": tests(tag, "base")}
    if head is None or base is None:
        report["gates"][f"same_dtype_bytes_{tag}"] = False
        continue
    same = [k for k in head if k.rsplit(" ", 1)[1] in SAME]
    mixed = [k for k in head if k not in same]
    n, total = equal(head, base, same)
    report["gates"][f"same_dtype_bytes_{tag}"] = n == total == 24
    m, mtotal = equal(head, base, mixed)
    if tag == "214":
        report["gates"]["mixed_bytes_214"] = m == mtotal == 24
    report["reported"][f"bytes_{tag}"] = {"same_dtype": f"{n}/{total}", "mixed": f"{m}/{mtotal}"}
    report["reported"][f"max_error_{tag}"] = {
        tree: {g: max(d[k][1] for k in d if k.endswith(g)) for g in GROUPS}
        for tree, d in (("head", head), ("base", base))
    }
for tree in ("head", "base"):
    a, b = load("213", tree), load("214", tree)
    if a and b:
        report["reported"][f"213_vs_214_{tree}"] = {
            g: "%d/%d" % equal(a, b, [k for k in a if k.endswith(g)]) for g in GROUPS
        }
report["reported"]["ptx"] = {
    p.stem: p.read_text().strip().splitlines() for p in sorted(out.glob("ptx-*.txt"))
}
report["ok"] = all(report["gates"].values()) and len(report["gates"]) == 5
(out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
for name, value in report["gates"].items():
    print(f"gate {name}: {value}")
for name, value in report["reported"].items():
    print(f"{name}: {json.dumps(value)}")
print(f"ok: {report['ok']}")
sys.exit(0 if report["ok"] else 1)
