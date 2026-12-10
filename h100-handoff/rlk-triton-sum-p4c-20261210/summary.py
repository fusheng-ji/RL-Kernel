"""P4c summary: gates and timings from one P4c results folder.

python summary.py <OUT>   (writes <OUT>/summary.json; exit 0 when every gate holds)

Gates:
- tests_7 / tests_8: test_pair_tree.py at 2e7cb5e8d passes in each venv;
- bytes_7 / bytes_8: every digest of sum_probe.py at 2e7cb5e8d equals c0f48e085's (same venv).

Reported: RMSNorm GPU-event and host time per tree, the mean of the two passes, and the ratios
c / m and n / m for each case.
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


exits = dict(
    line.split(" exit=") for line in open(os.path.join(out, "exits.txt")).read().split("\n") if line
)
gates, reported = {}, {"tests": {}, "bytes": {}, "time_us": {}, "ratio": {}}
for v in ("7", "8"):
    tail = open(os.path.join(out, f"test-n{v}.txt")).read().strip()
    reported["tests"][v] = tail
    gates[f"tests_{v}"] = (
        exits.get(f"test-n{v}") == "0" and "failed" not in tail and "passed" in tail
    )
    try:
        fc, fn = flat(load(f"probe-c{v}.json")["cases"]), flat(load(f"probe-n{v}.json")["cases"])
        keys = [k for k in fc if isinstance(fc[k], str)]
        same = sum(fc[k] == fn.get(k) for k in keys)
        errors = [k for k in fc if k.endswith("error")] + [k for k in fn if k.endswith("error")]
        reported["bytes"][v] = {"equal": same, "digests": len(keys), "errors": errors}
        gates[f"bytes_{v}"] = bool(keys) and same == len(keys) and not errors
    except (OSError, KeyError, ValueError) as exc:
        reported["bytes"][v] = f"{type(exc).__name__}: {exc}"
        gates[f"bytes_{v}"] = False
for v in ("7", "8"):
    per = {}
    for t in ("m", "c", "n"):
        runs = []
        for p in ("1", "2"):
            try:
                runs.append(load(f"time{p}-{t}{v}.json")["cases"])
            except (OSError, KeyError, ValueError):
                pass
        if not runs:
            continue
        per[t] = {
            case: {
                m: round(sum(r[case][m] for r in runs) / len(runs), 2)
                for m in ("gpu_us", "host_us")
            }
            for case in runs[0]
        }
    reported["time_us"][v] = per
    if "m" in per:
        reported["ratio"][v] = {
            f"{t}/m": {
                case: {
                    m: round(per[t][case][m] / per["m"][case][m], 3) for m in ("gpu_us", "host_us")
                }
                for case in per["m"]
            }
            for t in ("c", "n")
            if t in per
        }
summary = {"gates": gates, "reported": reported, "ok": all(gates.values()) and len(gates) == 4}
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
    f.write("\n")
for k, v in gates.items():
    print(f"gate {k}: {v}")
print(json.dumps(reported["tests"]), json.dumps(reported["bytes"]))
for v, r in reported["ratio"].items():
    for tm, cases in r.items():
        for case, x in cases.items():
            print(f"triton{v} {tm} {case:16s} gpu {x['gpu_us']:.3f}x host {x['host_us']:.3f}x")
print("ok:", summary["ok"])
sys.exit(0 if summary["ok"] else 1)
