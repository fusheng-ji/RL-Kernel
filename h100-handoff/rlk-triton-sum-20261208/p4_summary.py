"""P4: gates and a summary from the files p4.sh wrote.

    python -I p4_summary.py <OUT>

Writes <OUT>/summary.json and prints it. Exit 0 when every gate holds.
Gates:
  same_bytes_across_tritons  head: no digest differs between Triton 3.7.1 and 3.8.0
                             (base: reported)
  inputs_equal               no probe input differs between any two runs
  grpo_batch_independent     head: 0 of the sweep's pairs change bytes, in both venvs
  no_new_test_failures       per venv: every test that fails at the head also fails at the base
  new_tests_pass             per venv: the head's new tests (test_pair_tree.py and the grpo batch
                             test) ran and none failed
  sm90_tests_ran             on SM90 with the SM90 build: TestCudaSM90Correctness ran at the head
                             in the torch 2.14 venv and none of it failed
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

NEW_TEST = "test_triton_group_advantages_do_not_depend_on_the_other_groups"


def _compare(path: Path) -> dict:
    res: dict = {"diff": [], "input_differs": [], "err": {}, "time": {}}
    if not path.is_file():
        return {"missing": True}
    for line in path.read_text().splitlines():
        if line.startswith("DIFF"):
            res["diff"].append(line.split()[1].rstrip(":"))
        elif line.startswith("INPUT DIFFERS"):
            res["input_differs"].append(line.split()[2].rstrip(":"))
        elif line.startswith("err"):
            m = re.match(r"err\s+(\S+): (\S+) \| (\S+)", line)
            if m:
                res["err"][m[1]] = [float(m[2]), float(m[3])]
        elif line.startswith("time"):
            m = re.match(r"time\s+(\S+): (\S+) \| (\S+) ms \((\S+)x\)", line)
            if m:
                res["time"][m[1]] = [float(m[2]), float(m[3]), float(m[4])]
    return res


def _junit(path: Path) -> dict:
    if not path.is_file():
        return {"missing": True}
    cases = ET.parse(path).getroot().iter("testcase")
    out: dict = {"passed": [], "failed": [], "skipped": []}
    for c in cases:
        name = f"{c.get('classname')}::{c.get('name')}"
        if c.find("failure") is not None or c.find("error") is not None:
            out["failed"].append(name)
        elif c.find("skipped") is not None:
            out["skipped"].append(name)
        else:
            out["passed"].append(name)
    return out


def main() -> int:
    out = Path(sys.argv[1])
    res: dict = {
        "env": (out / "env.txt").read_text().splitlines() if (out / "env.txt").is_file() else []
    }
    cmp_ = {
        name: _compare(out / f"{name}.txt")
        for name in ("base-371-vs-380", "head-371-vs-380", "base-vs-head-371", "base-vs-head-380")
    }
    res["tritons"] = {
        k: len(cmp_[k].get("diff", [])) for k in ("base-371-vs-380", "head-371-vs-380")
    }
    res["base_differs_across_tritons"] = cmp_["base-371-vs-380"].get("diff", [])
    res["head_differs_across_tritons"] = cmp_["head-371-vs-380"].get("diff", [])
    res["error_vs_fp64"] = {
        k: cmp_[k].get("err", {}) for k in ("base-vs-head-371", "base-vs-head-380")
    }
    res["error_head_over_base_max"] = max(
        (h / b for c in res["error_vs_fp64"].values() for b, h in c.values() if b > 0), default=None
    )
    res["time_head_over_base"] = {
        k: {n: t[2] for n, t in cmp_[k].get("time", {}).items()}
        for k in ("base-vs-head-371", "base-vs-head-380")
    }
    res["sweeps"] = {}
    for p in sorted(out.glob("sweep-*.json")):
        r = json.loads(p.read_text())
        res["sweeps"][p.stem[len("sweep-") :]] = {"cases": r["cases"], "n_differ": r["n_differ"]}
    res["tests"] = {}
    for t in ("b7", "h7", "b8", "h8"):
        j = _junit(out / f"junit-{t}.xml")
        res["tests"][t] = (
            j
            if j.get("missing")
            else {k: len(v) for k, v in j.items()} | {"failed_names": j["failed"]}
        )
        res["tests"][t]["_j"] = j
    gates: dict = {}
    head_cmp = cmp_["head-371-vs-380"]
    gates["same_bytes_across_tritons"] = not head_cmp.get("missing") and not head_cmp["diff"]
    gates["inputs_equal"] = all(
        not c.get("missing") and not c["input_differs"] for c in cmp_.values()
    )
    heads = [v for k, v in res["sweeps"].items() if k.startswith("head-")]
    gates["grpo_batch_independent"] = len(heads) == 2 and all(v["n_differ"] == 0 for v in heads)
    nnf, ntp = True, True
    for b, h in (("b7", "h7"), ("b8", "h8")):
        jb, jh = res["tests"][b]["_j"], res["tests"][h]["_j"]
        if jb.get("missing") or jh.get("missing"):
            nnf = ntp = False
            continue
        new = set(jh["failed"]) - set(jb["failed"])
        res["tests"][h]["new_failures"] = sorted(new)
        nnf = nnf and not new
        mine = [n for n in jh["passed"] + jh["failed"] if "test_pair_tree" in n or NEW_TEST in n]
        res["tests"][h]["new_tests_run"] = len(mine)
        ntp = ntp and bool(mine) and not any(n in jh["failed"] for n in mine)
    gates["no_new_test_failures"] = nnf
    gates["new_tests_pass"] = ntp
    h8 = res["tests"]["h8"]["_j"]
    sm90_line = next((line for line in res["env"] if line.startswith("h8 ")), "")
    on_sm90 = " cc 9.0 " in sm90_line and " sm90 True" in sm90_line
    res["sm90_build_on_sm90"] = on_sm90
    if on_sm90:
        sm = [
            n for n in h8.get("passed", []) + h8.get("failed", []) if "TestCudaSM90Correctness" in n
        ]
        res["sm90_tests"] = {"ran": len(sm), "failed": [n for n in sm if n in h8.get("failed", [])]}
        gates["sm90_tests_ran"] = bool(sm) and not res["sm90_tests"]["failed"]
    for t in res["tests"].values():
        t.pop("_j", None)
    res["gates"] = gates
    res["ok"] = all(gates.values())
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
