"""T21: gates and timings of one run folder in summary.json (reads the run's files only).

    python -I summary.py <OUT>

Gate: every test file of stage test passes; R/R is 192 of 192 equal in each of its four
phases for both attentions; the head's probe equals T17's. Reported: the same with quack
forced, the base's probe, and the timings (host: median wall per round; profile: wall and
kernel time and launches per case and phase).
"""

import json
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
s: dict = {"gate": {}, "reported": {}, "host_ms": {}, "profile": {}}


def tail(name):
    p = out / f"pytest-{name}.txt"
    if not p.exists():
        return None
    lines = [x for x in p.read_text().splitlines() if re.search(r"\d+ (passed|failed)", x)]
    return lines[-1] if lines else "no summary line"


def rr(att, arm):
    p = out / f"rr-{att}-{arm}" / "consistency.log"
    if not p.exists():
        return None
    for line in reversed(p.read_text().splitlines()):
        if line.startswith("{") and '"totals"' in line:
            t = json.loads(line)
            ok = not t["errors"] and all(
                v["equal"] == v["pairs"] == 192 for v in t["totals"].values()
            )
            return {"ok": ok, **{k: f'{v["equal"]}/{v["pairs"]}' for k, v in t["totals"].items()}}
    return {"ok": False, "note": "no totals line"}


def probe(p):
    f = out / f"probe-compare-{p}.json"
    return json.loads(f.read_text()).get("ok") if f.exists() else None


exits = dict(
    line.rsplit(" exit=", 1)
    for line in (out / "exits.txt").read_text().splitlines()
    if " exit=" in line
)
s["exits_nonzero"] = {k: v for k, v in exits.items() if v != "0"}
GATED = {
    "build.log",
    "build-base.log",
    "test-base-gemm",
    "test-units",
    "test-image",
    "rr-h3_full-default",
    "rr-fa4-default",
    "probe-head",
    "probe-compare-head",
}
for name in ("base-gemm", "units", "image"):
    s["gate"][f"test-{name}"] = tail(name)
for name in ("quack-base-gemm", "quack-units"):
    s["reported"][f"test-{name}"] = tail(name)
for att in ("h3_full", "fa4"):
    s["gate"][f"rr-{att}"] = rr(att, "default")
    s["reported"][f"rr-{att}-quack"] = rr(att, "quack")
s["gate"]["probe-head-vs-t17"] = probe("head")
s["reported"]["probe-head-quack-vs-t17"] = probe("head-quack")
s["reported"]["probe-base-vs-t17"] = probe("base")
for f in sorted(out.glob("host-*-[12].txt")):
    for m in re.finditer(r"=== (.+?): wall median ([\d.]+) ms", f.read_text()):
        s["host_ms"].setdefault(f.stem, {})[m.group(1)] = float(m.group(2))
for name in ("head", "head-quack", "base"):
    f = out / f"profile-{name}" / "profile.json"
    if not f.exists():
        continue
    for case, phases in json.loads(f.read_text())["cases"].items():
        for phase, v in phases.items():
            if isinstance(v, dict) and "wall_s_median" in v:
                s["profile"].setdefault(name, {})[f"{case}/{phase}"] = {
                    "wall_ms": round(v["wall_s_median"] * 1e3, 1),
                    "kernel_ms": round(v["kernel_ms_total"], 1),
                    "launches": v.get("launches"),  # not recorded by the base tree's tool
                }
tests = [s["gate"][f"test-{n}"] for n in ("base-gemm", "units", "image")]
tests_ok = all(
    isinstance(v, str) and re.search(r"\d+ passed", v) and "failed" not in v for v in tests
)
s["ok"] = bool(
    tests_ok
    and all(s["gate"][f"rr-{a}"] and s["gate"][f"rr-{a}"]["ok"] for a in ("h3_full", "fa4"))
    and s["gate"]["probe-head-vs-t17"] is True
    and not GATED & set(s["exits_nonzero"])
)
(out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
print(json.dumps(s, indent=1))
sys.exit(0 if s["ok"] else 1)
