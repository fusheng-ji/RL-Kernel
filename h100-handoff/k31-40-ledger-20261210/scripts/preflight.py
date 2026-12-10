"""Preflight of the item 40 ledger H100 handoff (row 54's harness).

Checks the code trees, Miles revision, image identity and idle GPUs.

Exit 0 ok, 3 identity or tree mismatch, 96 GPUs not idle or not the requested count.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys


def git(repo, *args):
    cmd = ["git", "-c", f"safe.directory={repo}", "-C", repo, *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f"ERR {r.stderr.strip()[:120]}"


def version(name):
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # recorded, compared like any other value
        return f"ERR {type(exc).__name__}"
    return str(getattr(mod, "__version__", "?"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", required=True)
    ap.add_argument("--miles", required=True)
    ap.add_argument("--ngpu", type=int, required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    exp = json.load(open(a.expected))

    import torch

    got = {
        "rlk_head": git(a.w, "rev-parse", "HEAD"),
        "rlk_status": git(a.w, "status", "--porcelain", "--untracked-files=no").splitlines(),
        "miles": git(a.miles, "rev-parse", "HEAD"),
        "miles_status": git(a.miles, "status", "--porcelain", "--untracked-files=no").splitlines(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ninja": bool(shutil.which("ninja")),
        "pytest": bool(shutil.which("pytest")) or version("pytest") != "ERR ModuleNotFoundError",
    }
    for d in exp["trees"]:
        got[f"tree:{d}"] = git(a.w, "rev-parse", f"HEAD:{d}")
    for m in exp["modules"]:
        got[m] = version(m)

    problems = []
    for d, sha in exp["trees"].items():
        if got[f"tree:{d}"] != sha:
            problems.append(f"tree {d}: {got[f'tree:{d}']} != {sha}")
    for key in ("miles", "torch", "cuda"):
        if got[key] != exp[key]:
            problems.append(f"{key}: {got[key]} != {exp[key]}")
    for m, v in exp["modules"].items():
        if got[m] != v:
            problems.append(f"{m}: {got[m]} != {v}")
    for key in ("rlk_status", "miles_status"):
        if got[key]:
            problems.append(f"{key} not clean: {got[key][:3]}")
    for key in ("ninja", "pytest"):
        if not got[key]:
            problems.append(f"{key} missing")

    gpus, busy = [], []
    n = torch.cuda.device_count()
    for i in range(n):
        torch.cuda.set_device(i)
        free, total = torch.cuda.mem_get_info()
        p = torch.cuda.get_device_properties(i)
        used = (total - free) / 2**30
        gpus.append(
            {
                "name": p.name,
                "cc": f"{p.major}.{p.minor}",
                "total_gib": round(total / 2**30, 2),
                "used_gib_at_start": round(used, 2),
            }
        )
        if used > float(os.environ.get("K31_54_IDLE_MAX_GIB", "1.0")):  # dry runs with ballast only
            busy.append(i)
    got["gpus"] = gpus
    got["problems"] = problems
    if n != a.ngpu or busy:
        got["gpu_problem"] = f"visible {n}, wanted {a.ngpu}, busy {busy}"
    with open(a.out, "w") as f:
        json.dump(got, f, indent=1, sort_keys=True)
    print(
        json.dumps(
            {k: got[k] for k in ("rlk_head", "miles", "torch", "cuda", "gpus", "problems")},
            indent=1,
        )
    )
    if "gpu_problem" in got:
        print("GPU check failed:", got["gpu_problem"])
        return 96
    if problems:
        print("identity check failed")
        return 3
    print("preflight ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
