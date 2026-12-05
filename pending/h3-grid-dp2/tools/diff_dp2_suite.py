"""Head vs base over the three parts of a `pytest -v -rfEs` run of the grid test files: totals per side, the tests
whose outcome differs, and the tests on one side only.  usage: diff_dp2_suite.py <head folder> <base folder>
Each folder holds a/, b/, c/ with tests.log. Part a stopped at its time limit inside test_h3_ring_attention.py on
both sides, so that file's entries are taken from part c (it and test_h3_strict_scheduler.py alone)."""
import collections, re, sys
from pathlib import Path

LINE = re.compile(r"^(tests/\S+::\S+(?:\[.*?\])?) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)")
SUMMARY = re.compile(r"^(FAILED|ERROR) (tests/\S+::\S+(?:\[.*?\])?)")


def results(folder: Path) -> dict:
    out = {}
    for part in ("a", "b", "c"):
        r = {}
        for line in (folder / part / "tests.log").read_text(errors="replace").splitlines():
            m = LINE.match(line)
            if m:
                r[m.group(1)] = m.group(2)
            m = SUMMARY.match(line)
            if m:  # a teardown error after a pass counts as an error
                r[m.group(2)] = "ERROR" if r.get(m.group(2)) == "PASSED" else m.group(1)
        if part == "a":
            r = {k: v for k, v in r.items() if "test_h3_ring_attention.py::" not in k}
        out.update(r)
    return out


head, base = (results(Path(a)) for a in sys.argv[1:3])
for name, r in (("head", head), ("base", base)):
    files = collections.Counter(k.split("::")[0].rsplit("/", 1)[-1] for k in r)
    print(name, len(r), dict(collections.Counter(r.values())), "in", len(files), "files")
    for f, n in sorted(files.items()):
        print("  ", f, n)
print("outcome differs:", sorted(k for k in set(head) & set(base) if head[k] != base[k]))
print("only on head:", len(set(head) - set(base)))
for k in sorted(set(head) - set(base)):
    print("  ", head[k], k)
print("only on base:", sorted(set(base) - set(head)))
