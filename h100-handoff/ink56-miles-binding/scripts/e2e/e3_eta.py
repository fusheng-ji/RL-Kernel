#!/usr/bin/env python3
"""E3 progress and projected end, from the running stage.

usage: e3_eta.py <RUN> <WINDOW_END_UTC, e.g. 2026-12-11T02:00:00Z> [<arm A H6 train.log>]
                 [--job <slurm job id> | --job-end <ISO time with offset>]

Prints steps done, the mean step time so far, and two projections of the end of step 99:
  naive : remaining steps x mean strict step time (steps 1 on; conservative, as step
          times fall with the response length)
  paired: arm A's remaining step times x (strict / arm A over the steps both have done)
          [needs arm A's train.log]
Each projection adds 15 min for the final export and teardown.

The deadline is the earlier of the window end and the job's own end (its Slurm time limit,
which kills the run whatever the window says). The job end comes from --job-end, else from
`squeue -o %e` for --job, else for the job id that strict_stage.sh recorded in
<RUN>/strict_launch_env.txt. Verdict "fits" or "over" against that deadline; when the job
end cannot be found, the verdict is against the window only and says so.
"""
import argparse
import ast
import datetime as dt
import os
import re
import subprocess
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


def iso_utc(text):
    stamp = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise SystemExit(f"{text!r} has no UTC offset; write it as e.g. 2026-12-10T11:54:00Z")
    return stamp.timestamp()


def recorded_job(run):
    path = os.path.join(run, "strict_launch_env.txt")
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if line.startswith("slurm_job_id ") and len(line.split()) > 1:
                return line.split()[1]
    return None


def job_end(job):
    """End of a running Slurm job, from squeue (printed in this machine's local time)."""
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"squeue failed: {e}"
    try:
        # squeue and this script share the process environment, so a naive stamp is local time here.
        return dt.datetime.fromisoformat(out).timestamp(), f"squeue -j {job} %e = {out} (local)"
    except ValueError:
        return None, f"squeue -j {job} %e gave {out!r}"


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("run")
ap.add_argument("window_end", help="window end in UTC, e.g. 2026-12-11T02:00:00Z")
ap.add_argument("arm_a_log", nargs="?")
src = ap.add_mutually_exclusive_group()
src.add_argument("--job", help="Slurm job id of the stage (or of the allocation it runs in)")
src.add_argument("--job-end", help="job end with UTC offset, e.g. 2026-12-10T11:54:00Z")
args = ap.parse_args()

window = iso_utc(args.window_end)
if args.job_end:
    jend, how = iso_utc(args.job_end), "--job-end"
else:
    job = args.job or recorded_job(args.run)
    jend, how = (
        job_end(job) if job else (None, "no --job and no slurm_job_id in strict_launch_env.txt")
    )
deadlines = {"window": window}
if jend is not None:
    deadlines["job"] = jend
which = min(deadlines, key=deadlines.get)
end = deadlines[which]

log = os.path.join(args.run, "run", "train.log")
b = step_times(log)
done = len(set(int(n) for n in STEP.findall(open(log, errors="replace").read())))
now = time.time()
tail = 15 * 60
print(f"steps done {done} / 100; strict step times known {len(b)}")
warm = [b[n] for n in sorted(b) if n >= 1]
if not warm:
    raise SystemExit("no step after step 0 yet; rerun after step 2")
mb = sum(warm) / len(warm)
proj = {"naive": now + (100 - done) * mb + tail}
if args.arm_a_log and os.path.exists(args.arm_a_log):
    a = step_times(args.arm_a_log)
    both = [n for n in b if n >= 1 and n in a]
    if both:
        ratio = sum(b[n] for n in both) / sum(a[n] for n in both)
        rest = sum(a.get(n, 0) for n in range(done, 100))
        proj["paired"] = now + ratio * rest + tail
        print(f"strict / arm A step time over steps {both[0]}-{both[-1]}: {ratio:.3f}")
print(f"mean strict step time (steps 1-{max(b)}): {mb:.1f} s")
print(f"window end {utc(window)}")
if jend is None:
    print(f"WARNING job end unknown ({how}):")
    print("  the verdict ignores the job's time limit; pass --job or --job-end")
else:
    print(f"job end    {utc(jend)} ({how})")
print(f"deadline   {utc(end)} ({which})")
for k, t in proj.items():
    margin = (end - t) / 3600
    verdict = "fits" if t <= end else "over"
    print(f"{k:6s}: end {utc(t)}, {verdict} (margin {margin:+.1f} h to the {which} end)")
