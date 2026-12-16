#!/usr/bin/env python3
"""Stand-in for <trainer-python> in selftest.sh: no GPU, no tensors of the real size.

- `-m pip ...`: prints nothing.
- `-m torch.distributed.run ... -m tests.distributed.tp.check_qwen3_fixed ... --output D`: writes
  D/report.json and one small D/x.pt; exits 1 if D's name is in $FAKE_FAIL_RUN.
- `-m torch.distributed.run ... -m tests.distributed.tp.check_tp_ppo_rollout ...`: exits 0.
- `-m tools.validation.models.qwen3_ppo.compare_fixed ... --thresholds T --output O`: writes O with
  every tensor at half its bound in T, or one tensor at twice its bound (exit 1) if O's run name is
  in $FAKE_FAIL_COMPARE; adds an `explained_updates` entry when $FAKE_EXPLAINED is set.
- `<path>.py ...`: runs that script with this interpreter.
Before any of the above, the flags given to the target module (the one after the last `-m`) are
checked against the `add_argument` flags in that module's source under the current directory (the
runner runs in <src>): an unknown flag exits 2 with argparse's message, as the real script would.
$FAKE_SLEEP seconds are slept in every training run (to test the caps).
"""

import hashlib
import json
import os
import re
import runpy
import sys
import time
from pathlib import Path


def arg(name):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else None


def listed(env, name):
    return name in os.environ.get(env, "").split(",")


def unknown_flags(a):
    """Flags after the target module that its parser in the checkout does not define."""
    if "-m" not in a:
        return []
    i = len(a) - 1 - a[::-1].index("-m")
    source = Path(*a[i + 1].split(".")).with_suffix(".py")
    if not source.is_file():
        return []
    known = set(re.findall(r"""add_argument\(\s*["'](--[\w-]+)["']""", source.read_text()))
    given = [x.split("=")[0] for x in a[i + 2 :] if x.startswith("--")]
    return [f for f in given if f not in known]


def main():
    a = sys.argv[1:]
    if a[:2] == ["-m", "pip"]:
        return 0
    bad = unknown_flags(a)
    if bad:
        print(f"fake_python: error: unrecognized arguments: {' '.join(bad)}", file=sys.stderr)
        return 2
    if a and a[0].endswith(".py"):
        sys.argv = a
        runpy.run_path(a[0], run_name="__main__")
        return 0
    if "tests.distributed.tp.check_qwen3_fixed" in a:
        time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
        out = Path(arg("--output"))
        if listed("FAKE_FAIL_RUN", out.name):
            print("simulated training failure", file=sys.stderr)
            return 1
        out.mkdir()
        (out / "x.pt").write_bytes(b"0" * 16)
        (out / "report.json").write_text(
            json.dumps(
                dict(
                    status="fixed_candidate_complete",
                    commit="fake",
                    seconds=1.0,
                    peak_allocated_bytes=40 * 2**30,
                    framework=arg("--framework"),
                    precision=arg("--precision"),
                    role=arg("--role"),
                    tp=int(arg("--nproc_per_node") or 0),
                )
            )
        )
        return 0
    if "tests.distributed.tp.check_tp_ppo_rollout" in a:
        return 0
    if "tools.validation.models.qwen3_ppo.compare_fixed" in a:
        out, thresholds = Path(arg("--output")), Path(arg("--thresholds"))
        if out.exists():
            raise ValueError("never overwrite reference or failed comparison")
        bounds = json.loads(thresholds.read_text())["bounds"]
        run = out.stem if out.name != "comparison.json" else out.parent.name
        fail = listed("FAKE_FAIL_COMPARE", run)
        errors = {n: dict(max_abs=b["max_abs"] / 2, relative_l2=0.0) for n, b in bounds.items()}
        first = next(n for n in bounds if "/update/" in n)
        explained = {}
        if fail:
            errors[first]["max_abs"] = bounds[first]["max_abs"] * 2
            if os.environ.get("FAKE_EXPLAINED") and "--checkpoint" in a:
                explained[first] = dict(passed=True, max_residual_ulps=1.0)
        status = "failed" if fail and not explained else "passed"
        out.write_text(
            json.dumps(
                dict(
                    status=status,
                    errors=errors,
                    failures=[first] if status == "failed" else [],
                    explained_updates=explained,
                    thresholds_sha256=hashlib.sha256(thresholds.read_bytes()).hexdigest(),
                )
            )
        )
        return 1 if status == "failed" else 0
    print(f"fake_python: unexpected arguments {a}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
