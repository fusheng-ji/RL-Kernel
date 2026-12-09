#!/usr/bin/env python3
"""E3 progress and projected end, from the running stage.

usage: e3_eta.py <RUN> <WINDOW_END_UTC, e.g. 2026-12-11T02:00:00Z> [<arm A H6 train.log>]

Prints steps done, the mean step time so far, and two projections of the end of step 99:
  naive : remaining steps x mean strict step time (steps 1 on; conservative, as step
          times fall with the response length)
  paired: arm A's remaining step times x (strict / arm A over the steps both have done)
          [needs arm A's train.log]
Each projection adds 15 min for the final export and teardown. Verdict "fits" or "over"
against the window end.
"""
import ast
import datetime as dt
import os
import re
import sys
import time

PERF = re.compile(r"perf (\d+): (\{.*\})")
STEP = re.compile(r" - step (\d+): ")


def step_times(path):
    out = {}
    for n, d in PERF.findall(open(path, errors="replace").read()):
        v = ast.literal_eval(re.sub(r"-?\b(nan|inf)\b", "None", d)).get("perf/step_time")
        if v is not None:
            out[int(n)] = v
    return out


run, end = sys.argv[1], dt.datetime.fromisoformat(sys.argv[2].replace("Z", "+00:00")).timestamp()
log = os.path.join(run, "run", "train.log")
b = step_times(log)
done = len(set(int(n) for n in STEP.findall(open(log, errors="replace").read())))
now = time.time()
tail = 15 * 60
print(f"steps done {done} / 100; strict step times known {len(b)}")
warm = [b[n] for n in sorted(b) if n >= 1]
if not warm:
    sys.exit("no step after step 0 yet; rerun after step 2")
mb = sum(warm) / len(warm)
proj = {"naive": now + (100 - done) * mb + tail}
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    a = step_times(sys.argv[3])
    both = [n for n in b if n >= 1 and n in a]
    if both:
        ratio = sum(b[n] for n in both) / sum(a[n] for n in both)
        rest = sum(a.get(n, 0) for n in range(done, 100))
        proj["paired"] = now + ratio * rest + tail
        print(f"strict / arm A step time over steps {both[0]}-{both[-1]}: {ratio:.3f}")
print(f"mean strict step time (steps 1-{max(b)}): {mb:.1f} s")
for k, t in proj.items():
    at = dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"{k:6s}: end {at}, {'fits' if t <= end else 'over'} (margin {(end - t) / 3600:+.1f} h)")
