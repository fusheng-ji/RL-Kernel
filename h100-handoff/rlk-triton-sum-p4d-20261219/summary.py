"""P4d summary: gates from one P4d results folder.

python summary.py <OUT>   (writes <OUT>/summary.json; exit 0 when every gate holds)

Trees: m = main 3c483c623, p = 2e7cb5e8d (before the merge), n = c109a2479 (#1067's head).
After the merge, grpo_loss.py in n is main's file, so the `grpo/...` digests are expected to
follow m, and every other digest to follow p.

Gates (each per venv 7 = Triton 3.7.1, 8 = Triton 3.8.0, except the cross-Triton one):
- tests_<v>: the Tests file list fails no test in n that does not also fail in m;
- grpo_as_main_<v>: every grpo digest of n equals m's;
- rest_as_before_<v>: every other digest of n equals p's;
- rest_same_across_tritons: every non-grpo digest of n is the same under both venvs.
Reported: pass/fail lines, the failed test ids, and which digests differ across Tritons in m, p
and n.
"""

import json
import os
import sys

out = sys.argv[1]


def load(name):
    with open(os.path.join(out, name)) as f:
        return json.load(f)


def flat(d, prefix=""):
    res = {}
    if isinstance(d, dict):
        for k, v in d.items():
            res.update(flat(v, f"{prefix}{k}/"))
    else:
        res[prefix[:-1]] = d
    return res


def digests(name):
    cases = flat(load(name)["cases"])
    errors = [k for k in cases if k.endswith("error")]
    return {k: v for k, v in cases.items() if isinstance(v, str) and k not in errors}, errors


def lines(name):
    try:
        return [x for x in open(os.path.join(out, name)).read().split("\n") if x]
    except OSError:
        return None


gates, reported = {}, {
    "tests": {},
    "failed": {},
    "new_failures": {},
    "errors": {},
    "differ_across_tritons": {},
}
for v in ("7", "8"):
    for t in ("m", "n"):
        reported["tests"][f"{t}{v}"] = (lines(f"test-{t}{v}.txt") or ["missing"])[-1]
        reported["failed"][f"{t}{v}"] = lines(f"test-{t}{v}-failed.txt")
    fm, fn = reported["failed"][f"m{v}"], reported["failed"][f"n{v}"]
    new = sorted(set(fn) - set(fm)) if fm is not None and fn is not None else ["missing"]
    reported["new_failures"][v] = new
    gates[f"tests_{v}"] = not new and "passed" in reported["tests"][f"n{v}"]
probes = {}
for v in ("7", "8"):
    for t in ("m", "p", "n"):
        try:
            probes[t + v], err = digests(f"probe-{t}{v}.json")
        except (OSError, KeyError, ValueError) as exc:
            probes[t + v], err = {}, [f"{type(exc).__name__}: {exc}"]
        reported["errors"][t + v] = err
for v in ("7", "8"):
    m, p, n = probes["m" + v], probes["p" + v], probes["n" + v]
    ok = bool(n) and not reported["errors"]["n" + v]
    grpo = [k for k in n if k.startswith("grpo/")]
    rest = [k for k in n if not k.startswith("grpo/")]
    gates[f"grpo_as_main_{v}"] = ok and bool(grpo) and all(n[k] == m.get(k) for k in grpo)
    gates[f"rest_as_before_{v}"] = ok and bool(rest) and all(n[k] == p.get(k) for k in rest)
for t in ("m", "p", "n"):
    a, b = probes[t + "7"], probes[t + "8"]
    reported["differ_across_tritons"][t] = sorted(k for k in a if a[k] != b.get(k))
gates["rest_same_across_tritons"] = bool(probes["n7"]) and not [
    k for k in reported["differ_across_tritons"]["n"] if not k.startswith("grpo/")
]
reported["digests"] = len(probes["n8"])
summary = {"gates": gates, "reported": reported, "ok": all(gates.values()) and len(gates) == 7}
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
    f.write("\n")
for k, v in gates.items():
    print(f"gate {k}: {v}")
print(json.dumps(reported["tests"]))
print("new failures:", json.dumps(reported["new_failures"]))
for t, ks in reported["differ_across_tritons"].items():
    print(f"{t}: {len(ks)} of {len(probes[t + '7'])} digests differ across Tritons", ks)
print("ok:", summary["ok"])
sys.exit(0 if summary["ok"] else 1)
