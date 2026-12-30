"""Copy the comparison's artefacts into a redacted directory for the results branch.

The smoke package's rules and scan (t19s_collect.py), for several allocations: --hosts takes the two
hosts of every allocation in turn (node-a first), --jobs every job id. Copied: per attempt its
records, checks, statistics, configuration, evaluations and log tails, for the main and smoke
roots; the plan, the queue's state, comparison.json, pins and the build and prepare logs. Never
checkpoints, rollout dumps or name_resolve.

usage: python3 t20_collect.py --out DIR --hosts HOST_A,HOST_B[,...] --jobs JOB[,...]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.environ["SMOKE"])
import t19s_collect as C  # noqa: E402

C.ROOTS = {**C.ROOTS, "T17_OUT": "<T17_OUT>"}
TOP = ("t20.log", "t19s.log", "queue.out", "queue-errors.log", "queue-commands.log",
       "pins.json", "pins-snapshot.json", "pilot-a-areal.json", "plan-budget.txt", "check.txt",
       "comparison.json", "queue/plan.json", "queue/state.json",
       "build/build-check.txt", "build/fastpaths.txt", "build/gemm-cache.txt",
       "build/build.log", "prepare/prepare.log", "smoke/SMOKE_OK", "smoke/status.txt",
       "smoke/check.txt", "smoke/comparison.json", "smoke/queue/plan.json",
       "smoke/queue/state.json")  # fmt: skip
RUN = (*C.RUN, "logs/after.log", "logs/consistency-early.log", "eval/*/step_*.json",
       "eval-logs/*.log")  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--hosts", required=True, help="two per allocation, node-a first")
    parser.add_argument("--jobs", required=True, help="every job id")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; choose a new directory")
    hosts = [host for host in args.hosts.split(",") if host]
    jobs = [job for job in args.jobs.split(",") if job]
    if not jobs or len(hosts) < 2 or len(hosts) % 2:
        parser.error("give the job ids and two hosts per allocation")
    source = Path(os.environ["T20_OUT"])
    active, seen = C.rules([], jobs[0]), set()
    extra = [(re.compile(rf"(?<!\d){re.escape(job)}(?!\d)"), "<JOB>", True) for job in jobs[1:]]
    names = {}
    for index, host in enumerate(hosts):
        for name in (host, host.split(".")[0]):
            names[name] = f"node-{'ab'[index % 2]}"
    extra += [(re.compile(re.escape(name)), names[name], True)
              for name in sorted(names, key=len, reverse=True)]  # fmt: skip
    active = extra + active
    for name in TOP:
        if (source / name).is_file():
            C.copy(source / name, args.out, Path(name), active, seen)
    for kind in ("runs", "smoke/runs", "not-green"):
        for run in sorted((source / kind).iterdir()) if (source / kind).is_dir() else []:
            for path in sorted({path for pattern in RUN for path in run.glob(pattern)}):
                C.copy(path, args.out, path.relative_to(source), active, seen)
    found = sorted({line for job in jobs for line in C.leaks(args.out, hosts, job, seen)})
    for line in found:
        print(f"LEAK {line}")
    print("REDACTION OK" if not found else f"REDACTION FAILED ({len(found)})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
