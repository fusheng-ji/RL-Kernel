"""Head vs base over the parts of a `pytest -v -rfEs` run: per-test outcome, totals, and the tests that fail
only on one side.  usage: diff_test_runs.py <head folder> <base folder>
Each folder holds one sub-folder per part (p1, p2, ...) with tests.log. p2 stopped at its time limit inside
test_h3_pipeline.py on both sides, so its pipeline entries are taken from p2c (that file alone)."""
import collections, re, sys
from pathlib import Path

PARTS = ["p1", "p2", "p2b", "p2c", "p3", "p4"]
LINE = re.compile(r"^(tests/\S+::\S+(?:\[.*?\])?) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)")
SUMMARY = re.compile(r"^(FAILED|ERROR) (tests/\S+::\S+(?:\[.*?\])?)")


def results(folder: Path) -> dict:
    out = {}
    for part in PARTS:
        r = {}
        for line in (folder / part / "tests.log").read_text(errors="replace").splitlines():
            m = LINE.match(line)
            if m:
                r[m.group(1)] = m.group(2)
            m = SUMMARY.match(line)
            if m:  # a teardown error after a pass counts as an error
                r[m.group(2)] = "ERROR" if r.get(m.group(2)) == "PASSED" else m.group(1)
        if part == "p2":
            r = {k: v for k, v in r.items() if "test_h3_pipeline.py::" not in k}
        out.update(r)
    return out


head, base = (results(Path(a)) for a in sys.argv[1:3])
bad = lambda r: {k for k, v in r.items() if v in ("FAILED", "ERROR")}
for name, r in (("head", head), ("base", base)):
    print(name, len(r), dict(collections.Counter(r.values())))
only_head = sorted(bad(head) - bad(base))
print("fail on head, pass or skip on base:", [k for k in only_head if k in base])
print("fail on head, not in base (new tests):", len([k for k in only_head if k not in base]))
for k in only_head:
    if k not in base:
        print("  ", head[k], k)
print("fail on base only:", sorted(bad(base) - bad(head)))
print("tests only on head:", len(set(head) - set(base)), " only on base:", sorted(set(base) - set(head)))
