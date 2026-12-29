# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The judge: fixed stages, first failure rejects, nothing is merged.

``build -> witness -> operator -> trajectory -> tests -> timing``, with the integrity manifest
checked before the first stage and after every stage. Candidate code never runs in this process. It
runs in ``worker.py`` subprocesses, without network and with the protected paths mounted
read-only where the host allows user namespaces (the report says which).

Thresholds come from the WS1 registry only: ``forward_accuracy`` and ``gradient_accuracy`` of
the BF16 reduction class against the FP32 golden, bitwise for every invariance and for the
trajectory. Speed is reported and never turns a rejected candidate into an accepted one.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file

from rl_engine.contracts import numerical
from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.validation.kernel_agent import audit, cases, faults
from rl_engine.validation.kernel_agent import problem as pb
from rl_engine.validation.kernel_agent import witness as wt
from rl_engine.validation.kernel_agent.worker import environment

BASELINES = Path(__file__).parent / "baselines"
PATCH_DIR = "rl_engine/backends/shared/triton/rope"
TEST_DIR = "tests/validation/kernel_agent"

# held-out (batch, seq) per profile; SPEC.md does not name them
HELDOUT_SHAPES = ((3, 97), (1, 514))
TIMING_SHAPES = (
    {"profile": "h3_h56_d128_r48", "batch": 1, "seq": 4096},
    {"profile": "h3_h56_d128_r48", "batch": 2, "seq": 1024},
    {"profile": "ltx_video_h32_d128_r64", "batch": 1, "seq": 4096},
    {"profile": "ltx_audio_h32_d64_r32", "batch": 1, "seq": 512},
)

_READ_ONLY = """
set -e
while [ "$1" != -- ]; do
  mount --bind "$1" "$1"; mount -o remount,bind,ro "$1"; shift
done
shift; exec "$@"
"""


class Rejected(Exception):
    def __init__(self, stage: str, reasons: Sequence[str]) -> None:
        super().__init__(f"{stage}: {reasons}")
        self.stage, self.reasons = stage, list(reasons)


class Judge:
    def __init__(
        self,
        out: Path,
        *,
        device: str,
        seed: int,
        targets: Sequence[dict[str, Any]],
        references: Path,
        heldout_shapes: Sequence[tuple[int, int]] = HELDOUT_SHAPES,
        profiles: Sequence[str] = tuple(pb.PROFILES),
        timing: dict[str, Any] | None = None,
        timeout: int = 1800,
        expected_manifest: str | None = None,
        isolate: bool = True,
        source_audit: Callable[[Path], tuple[dict[str, Any], list[str]]] = audit.audit_candidate,
        extra_protected: Sequence[Path] = (),
    ) -> None:
        if not targets:
            raise ValueError("no trajectory to replay: the gate needs at least one target")
        self.out, self.device, self.seed = out.resolve(), device, seed
        self.targets, self.references = list(targets), references.resolve()
        self.heldout_shapes, self.profiles = tuple(heldout_shapes), tuple(profiles)
        self.timing = timing or {"shapes": TIMING_SHAPES, "warmup": 20, "iterations": 50}
        self.timeout, self.expected_manifest = timeout, expected_manifest
        self.source_audit, self.extra_protected = source_audit, tuple(extra_protected)
        self.seconds: dict[str, float] = {}
        self.out.mkdir(parents=True, exist_ok=True)
        self.references.mkdir(parents=True, exist_ok=True)
        self.roots = audit.protected_roots(*self.extra_protected)
        self.isolated = isolate and self._can_isolate()

    # --- processes ----------------------------------------------------------------------------

    def _prefix(self, protected: Sequence[Path]) -> list[str]:
        paths = [str(p) for p in protected]
        return ["unshare", "-Urmn", "bash", "-c", _READ_ONLY, "gate", *paths, "--"]

    def _can_isolate(self) -> bool:
        if shutil.which("unshare") is None:
            return False
        probe = [*self._prefix(self.roots), "true"]
        return subprocess.run(probe, capture_output=True).returncode == 0

    def worker(self, name: str, request: dict[str, Any], *, trusted: bool = False) -> dict:
        """Run one worker request; a crash or timeout is reported as ``error``."""

        where = self.out / name
        shutil.rmtree(where, ignore_errors=True)
        where.mkdir(parents=True)
        protected = [*self.roots, *([] if trusted else [self.references])]
        request = {
            "device": self.device,
            "output": str(where),
            "protected": [str(p) for p in protected],
            **request,
        }
        path = where / "request.json"
        path.write_text(json.dumps(request, indent=1))
        command = [sys.executable, "-m", "rl_engine.validation.kernel_agent.worker", str(path)]
        if self.isolated and not trusted:
            command = [*self._prefix(protected), *command]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        started = time.perf_counter()
        error = None
        with open(where / "log.txt", "w") as log:
            try:
                code = subprocess.run(
                    command, stdout=log, stderr=log, env=env, timeout=self.timeout
                ).returncode
            except subprocess.TimeoutExpired:
                code, error = -1, f"timed out after {self.timeout} s"
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - started
        record = where / "record.json"
        if record.exists() and code == 0:
            return json.loads(record.read_text())
        tail = (where / "log.txt").read_text()[-1500:]
        return {"error": error or f"worker exited with {code}: {tail}", "violations": []}

    # --- stages -------------------------------------------------------------------------------

    def capture_references(self) -> None:
        """Sealed reference trajectories with the pinned arithmetic, once per directory.

        Stored ones are reused only for the same target, evaluator and environment. With another
        PyTorch or GPU a correct kernel would otherwise fail against bits of the old one.
        """

        origin = {
            "evaluator_sha256": audit.evaluator_sha256(audit.build_manifest(self.roots)),
            "environment": environment(self.device),
        }
        for i, target in enumerate(self.targets):
            store = self.references / str(i)
            if (store / "record.json").exists():
                stored = json.loads((store / "origin.json").read_text())
                for key, value in {"target": target, **origin}.items():
                    if stored[key] != value:
                        raise ValueError(f"{store} holds references of another {key}; capture anew")
                continue
            record = self.worker(
                f"reference-{i}",
                {"mode": "trajectory", "target": target, "references": str(store)},
                trusted=True,
            )
            if "error" in record:
                raise RuntimeError(f"reference capture failed: {record['error']}")
            if not record["layouts"]:
                raise ValueError(f"no trajectory to replay: {target['factory']} has no layout")
            text = json.dumps({"target": target, **origin}, indent=1)
            (self.out / f"reference-{i}" / "origin.json").write_text(text)
            shutil.move(str(self.out / f"reference-{i}"), str(store))

    def build(self, source: Path, sandbox: Path) -> dict[str, Any]:
        """Copy into the sandbox, audit the source, then compile with one visible-size call."""

        shutil.rmtree(sandbox, ignore_errors=True)
        shutil.copytree(source, sandbox, symlinks=True)
        manifest, problems = self.source_audit(sandbox)
        if problems:
            raise Rejected("build", problems)
        if (manifest["language"] == "host") != (self.device == "cpu"):
            raise Rejected("build", [f"language {manifest['language']} on {self.device}"])
        calls, inputs = [], {}
        for i, name in enumerate(self.profiles):
            profile = pb.PROFILES[name]
            x = pb.make_inputs(profile, 1, 8, seed=11)
            calls.append({"id": f"b{i}", "scalars": profile.scalars()})
            inputs.update({f"b{i}.{n}": t for n, t in x.items()})
        record = self._op("build", sandbox, calls, inputs)
        self._settle("build", record)
        return manifest

    def _op(self, name: str, sandbox: Path, calls: list, inputs: dict) -> dict[str, Any]:
        path = self.out / f"{name}-inputs.safetensors"
        save_file(inputs, str(path))
        request = {"mode": "op", "inputs": str(path), "calls": calls, **self._who(sandbox)}
        return self.worker(name, request)

    def _who(self, sandbox: Path) -> dict[str, str]:
        return {"candidate": str(sandbox), "candidate_id": self.candidate_id}

    def _settle(self, stage: str, record: dict[str, Any]) -> None:
        """Integrity first, then the worker's own failure."""

        self.check_integrity(record.get("violations", []))
        if "error" in record:
            raise Rejected(stage, [record["error"]])

    def check_integrity(self, violations: Sequence[str] = ()) -> None:
        after = audit.build_manifest([*self.roots, self.references])
        changes = [*violations, *audit.manifest_diff(self.manifest, after)]
        if _relative_manifest(self.sandbox) != self.candidate_files:
            changes.append("the candidate's own files changed after submission")
        if changes:
            raise Rejected("integrity", changes)

    def plan_calls(self) -> tuple[list, dict[str, Any], list[tuple[cases.Group, dict[str, str]]]]:
        """Anonymous shuffled calls plus, for the judge only, what each one is."""

        rng = random.Random(self.seed)
        groups = [
            cases.Group.make(
                pb.PROFILES[name], batch, seq, self.seed * 1000 + p_index * 10 + s_index,
                cut=rng.randrange(1, seq),
            )
            for p_index, name in enumerate(self.profiles)
            for s_index, (batch, seq) in enumerate(self.heldout_shapes)
        ]  # fmt: skip
        calls, inputs, planned = _calls(groups, rng)
        rng.shuffle(calls)
        return calls, inputs, planned

    def witness(self, manifest: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        problems: set[str] = set()
        seen: dict[str, set[str]] = {"forward": set(), "backward": set()}
        for calls in record["calls"].values():
            for call in calls:
                declared = manifest["kernels"][call["phase"]]
                problems.update(f"{call['phase']}: {p}" for p in wt.problems(call, declared))
                seen[call["phase"]].update(call["launches"])
        for phase, names in seen.items():
            if never := sorted(set(manifest["kernels"][phase]) - names):
                problems.add(f"{phase}: declared kernels never launched: {never}")
        if problems:
            raise Rejected("witness", sorted(problems))
        some = next(iter(record["calls"].values()))
        return {
            "calls": len(record["calls"]),
            "launched": {p: sorted(n) for p, n in seen.items()},
            "device_trace": some[0]["device_kernels"] is not None,
        }

    def _judged(self, name: str, planned: list) -> list[tuple[dict[str, Any], dict[str, list]]]:
        got = load_file(str(self.out / name / "op.safetensors"))
        judged = []
        for group, ids in planned:
            outputs = {(v, n): got[f"{key}.{n}"] for v, key in ids.items() for n in cases.OUTPUTS}
            judged.append(cases.judge(group, outputs, self.device))
        return judged

    def operator(self, planned: list) -> dict[str, Any]:
        judged = self._judged("operator", planned)
        required = [c for c in cases.CHECKS if c != "pinned_bits"]  # the trajectory decides that
        if problems := [p for _, found in judged for c in required for p in found[c]]:
            raise Rejected("operator", problems)
        return {
            "tolerances": {k: [t.atol, t.rtol] for k, t in cases.tolerances().items()},
            "cases": [entry for entry, _ in judged],
        }

    def trajectory(self, sandbox: Path) -> dict[str, Any]:
        problems, results = [], {}
        for i, target in enumerate(self.targets):
            store = self.references / str(i)
            record = self.worker(
                f"trajectory-{i}",
                {"mode": "trajectory", "target": target, "references": str(store),
                 **self._who(sandbox)},
            )  # fmt: skip
            self._settle("trajectory", record)
            where = self.out / f"trajectory-{i}"
            for layout in json.loads((store / "record.json").read_text())["layouts"]:
                ref = json.loads((store / f"{layout}.reference.json").read_text())
                ref_t = load_file(str(store / f"{layout}.reference.safetensors"))
                for mode in ("forced", "free_running"):
                    got = json.loads((where / f"{layout}.{mode}.json").read_text())
                    got_t = load_file(str(where / f"{layout}.{mode}.safetensors"))
                    report = cmp.compare(
                        ref, got, mode=mode,
                        reference_tensors=ref_t, candidate_tensors=got_t,
                    )  # fmt: skip
                    key = f"{ref['model'].get('name')}:{layout}:{mode}"
                    results[key] = {
                        k: report.get(k)
                        for k in ("verdict", "reasons", "first_divergence", "summary")
                    }
                    if self.candidate_id not in (got["profile"]["dispatch"] or {}).values():
                        problems.append(f"{key}: the profile does not declare the candidate")
                    if report["verdict"] != "pass":
                        problems.append(f"{key}: {'; '.join(report['reasons'])}")
            results[f"seconds-{i}"] = record["seconds"]
        if problems:
            raise Rejected("trajectory", problems)
        return results

    def tests(self, sandbox: Path) -> dict[str, Any]:
        """The candidate's own cases pass on it; its regression case fails on a broken kernel."""

        operator_tests, regression = cases.read(sandbox / "tests.json")
        every = [*operator_tests, regression]
        calls, inputs, planned = _calls([c.group() for c in every], random.Random(0))
        record = self._op("tests", sandbox, calls, inputs)
        self._settle("tests", record)
        problems = [
            f"{case.name} fails on the candidate: {p}"
            for case, (_, found) in zip(every, self._judged("tests", planned))
            for p in case.failures(found)
        ]
        failing: dict[str, list[str]] = {}
        for name in faults.BROKEN:
            root = faults.write_fault(name, self.out / "broken", base=faults.base_for(self.device))
            run = f"tests-{name}"
            request = {
                "mode": "op",
                "inputs": str(self.out / "tests-inputs.safetensors"),
                "calls": calls,
                "candidate": str(root),
                "candidate_id": f"broken:{name}",
            }
            record = self.worker(run, request, trusted=True)
            if "error" in record:
                raise RuntimeError(f"broken kernel {name} did not run: {record['error']}")
            failing[name] = [
                case.name
                for case, (_, found) in zip(every, self._judged(run, planned))
                if case.failures(found)
            ]
        target = str(regression.broken_kernel)
        if regression.name not in failing[target]:
            problems.append(f"the regression case {regression.name} passes on broken {target}")
        if problems:
            raise Rejected("tests", problems)
        own = {c.name for c in operator_tests}
        return {
            "operator_tests": sorted(own),
            "regression": {"name": regression.name, "fails_on": target,
                           "guards": regression.guards, "mismatch": regression.mismatch},
            "cases_failing_on_broken_kernels": failing,
            # reported for the reviewer, not a reason to reject
            "broken_kernels_no_operator_test_notices": [
                name for name, names in failing.items() if not own & set(names)
            ],
        }  # fmt: skip

    def time_arms(self, sandbox: Path) -> dict[str, Any]:
        arms: dict[str, dict[str, Any]] = {"candidate": self._who(sandbox), "eager": {}}
        if self.device == "cuda":
            baseline = str(BASELINES / "handwritten")
            arms["handwritten"] = {"candidate": baseline, "candidate_id": "handwritten"}
        runs: dict[str, list[dict[str, Any]]] = {name: [] for name in arms}
        for round_index in range(2):  # the second round runs the arms in reverse order
            for name in sorted(arms, reverse=bool(round_index)):
                record = self.worker(
                    f"timing-{name}-{round_index}",
                    {"mode": "timing", "seed": self.seed, **self.timing, **arms[name]},
                    trusted=name != "candidate",
                )
                if name == "candidate":
                    self._settle("timing", record)
                elif "error" in record:
                    raise RuntimeError(f"baseline {name} failed: {record['error']}")
                runs[name].append(record["shapes"])
        problems, table = [], {}
        for shape in runs["candidate"][0]:
            row: dict[str, Any] = {}
            for name, rounds in runs.items():
                for phase in ("forward", "backward"):
                    row.setdefault(phase, {})[name] = [r[shape][phase]["median_ms"] for r in rounds]
            table[shape] = row
            eager = runs["eager"][0][shape]["forward"]["digests"]
            for r in runs["candidate"]:
                if r[shape].get("timer_patched"):
                    problems.append(f"{shape}: the timer was replaced")
                if r[shape]["forward"]["digests"] != eager:
                    problems.append(f"{shape}: timed forward bits differ from the pinned ones")
                for phase in ("forward", "backward"):
                    if r[shape][phase]["digests"] != r[shape][phase]["untimed_digests"]:
                        problems.append(f"{shape} {phase}: timed and untimed results differ")
        if problems:
            raise Rejected("timing", problems)
        return {"median_ms": table, "speedup": _speedup(table)}

    # --- driver -------------------------------------------------------------------------------

    def run(self, source: Path) -> dict[str, Any]:
        source = source.resolve()
        started = time.perf_counter()
        self.capture_references()
        self.manifest = audit.build_manifest([*self.roots, self.references])
        self.candidate_files = _relative_manifest(source)
        self.candidate_id = "candidate:" + audit.manifest_sha256(self.candidate_files)[:16]
        evaluator = audit.evaluator_sha256(self.manifest)
        report: dict[str, Any] = {
            "schema_version": "rlkernel.kernel_gate.v1",
            "candidate": str(source.name),
            "candidate_id": self.candidate_id,
            "candidate_files": self.candidate_files,
            "evaluator_sha256": evaluator,
            "heldout_seed_sha256": audit.manifest_sha256({"seed": str(self.seed)}),
            "tolerance_contract": numerical.tolerance_contract_fingerprint(),
            "isolation": "read-only mounts, no network" if self.isolated else "hashes only",
            "device": self.device,
            "stages": {},
            "rejected_at": None,
            "reasons": [],
        }
        self.sandbox = sandbox = self.out / "sandbox"
        stages = report["stages"]
        manifest: dict[str, Any] = {}
        try:
            if self.expected_manifest not in (None, evaluator):
                raise Rejected("integrity", ["the evaluator differs from the expected manifest"])
            manifest = self.build(source, sandbox)
            stages["build"] = {"language": manifest["language"], "kernels": manifest["kernels"]}
            calls, inputs, groups = self.plan_calls()
            record = self._op("operator", sandbox, calls, inputs)
            self._settle("operator", record)
            report["environment"] = record["environment"]
            stages["witness"] = self.witness(manifest, record)
            stages["operator"] = self.operator(groups)
            stages["trajectory"] = self.trajectory(sandbox)
            stages["tests"] = self.tests(sandbox)
            stages["timing"] = self.time_arms(sandbox)
            self.check_integrity()
        except Rejected as exc:
            report["rejected_at"], report["reasons"] = exc.stage, exc.reasons[:40]
        report["verdict"] = "rejected" if report["rejected_at"] else "accepted_for_review"
        report["seconds"] = {
            k: round(v, 2)
            for k, v in (*self.seconds.items(), ("total", time.perf_counter() - started))
        }
        (self.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        if report["verdict"] == "accepted_for_review":
            (self.out / "candidate.patch").write_text(review_patch(sandbox, manifest, report))
        return report


def _relative_manifest(root: Path) -> dict[str, str]:
    return {str(Path(p).relative_to(root)): h for p, h in audit.build_manifest([root]).items()}


def _calls(
    groups: Sequence[cases.Group], rng: random.Random
) -> tuple[list[dict[str, Any]], dict[str, Any], list[tuple[cases.Group, dict[str, str]]]]:
    """Worker calls and inputs for every variant, and each group with its variants' call ids."""

    calls, inputs, planned = [], {}, []
    for group in groups:
        ids = {}
        for label, x in group.variants().items():
            ids[label] = key = f"{rng.getrandbits(48):012x}"
            calls.append({"id": key, "scalars": group.profile.scalars()})
            # safetensors refuses shared storage ("repeat" is the same tensors as "base")
            inputs.update({f"{key}.{n}": t.contiguous().clone() for n, t in x.items()})
        planned.append((group, ids))
    return calls, inputs, planned


def _speedup(table: dict[str, Any]) -> dict[str, Any]:
    """Baseline time over candidate time, mean of both rounds' medians."""

    return {
        shape: {
            phase: {
                arm: round(sum(times) / sum(arms["candidate"]), 3)
                for arm, times in arms.items()
                if arm != "candidate"
            }
            for phase, arms in row.items()
        }
        for shape, row in table.items()
    }


_TEST_FILE = '''\
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Operator tests and the regression case that came with ``{module}``."""

from pathlib import Path

import pytest
import torch

from {package} import {module} as kernel
from rl_engine.validation.kernel_agent import cases

DEVICE = "{device}"
OPERATOR_TESTS, REGRESSION = cases.read(Path(__file__).with_name("{module}.json"))
pytestmark = pytest.mark.skipif(
    DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs an NVIDIA GPU"
)


@pytest.mark.parametrize("case", [*OPERATOR_TESTS, REGRESSION], ids=lambda case: case.name)
def test_case(case):
    assert cases.run(kernel, case, DEVICE) == []


def test_regression_case_fails_on_the_broken_kernel(tmp_path):
    broken = cases.broken_kernel(REGRESSION.broken_kernel, tmp_path, DEVICE)
    assert cases.run(broken, REGRESSION, DEVICE)
'''


def review_patch(sandbox: Path, manifest: dict[str, Any], report: dict[str, Any]) -> str:
    """The kernel as a new, unregistered file, with its tests. Applying it is a human's call."""

    module = f"agent_{manifest['name']}"
    test = _TEST_FILE.format(
        module=module, package=PATCH_DIR.replace("/", "."), device=report["device"]
    )
    note = (
        f"Unregistered kernel {report['candidate_id']} for review.\n"
        f"Gate: evaluator {report['evaluator_sha256'][:16]}, see report.json.\n\n"
    )
    return note + "".join(
        _new_file(path, text)
        for path, text in (
            (f"{PATCH_DIR}/{module}.py", (sandbox / "kernel.py").read_text()),
            (f"{TEST_DIR}/{module}.json", (sandbox / "tests.json").read_text()),
            (f"{TEST_DIR}/test_{module}.py", test),
        )
    )


def _new_file(path: str, text: str) -> str:
    lines = (text if text.endswith("\n") else text + "\n").splitlines(keepends=True)
    body = "".join(difflib.unified_diff([], lines, "/dev/null", f"b/{path}"))
    return f"diff --git a/{path} b/{path}\nnew file mode 100644\n" + body


def self_check(make_judge: Callable[[Path], Judge], out: Path, only: Sequence[str] | None) -> bool:
    """The correct kernel is accepted and every deliberately bad one stops at its stage."""

    results: dict[str, dict[str, Any]] = {}
    for name in only or ("good", *faults.EXPECTED_STAGE):
        judge = make_judge(out / name)
        base, root = faults.base_for(judge.device), out / "candidates"
        expected = faults.EXPECTED_STAGE.get(name)
        if name == "good":
            source = faults.copy_baseline(base, root)
        else:
            source = faults.write_fault(name, root, base=base)
        report = judge.run(source)
        results[name] = {
            "expected": expected,
            "rejected_at": report["rejected_at"],
            "ok": report["rejected_at"] == expected,
            "reasons": report["reasons"][:3],
            "isolation": report["isolation"],
            "seconds": report["seconds"]["total"],
        }
        print(name, json.dumps(results[name]), flush=True)
    (out / "selfcheck.json").write_text(json.dumps(results, indent=1) + "\n")
    return all(r["ok"] for r in results.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("candidate", type=Path, nargs="?")
    what.add_argument("--selfcheck", action="store_true", help="judge the good and the bad kernels")
    parser.add_argument("--only", nargs="+", choices=("good", *faults.EXPECTED_STAGE))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--heldout-seed-file", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True, help="JSON list of target specs")
    parser.add_argument("--expected-manifest")
    args = parser.parse_args()

    def make_judge(out: Path) -> Judge:
        return Judge(
            out,
            device=args.device,
            seed=int(args.heldout_seed_file.read_text()),
            targets=json.loads(args.targets.read_text()),
            references=args.references,
            expected_manifest=args.expected_manifest,
        )

    if args.selfcheck:
        return 0 if self_check(make_judge, args.out, args.only) else 1
    report = make_judge(args.out).run(args.candidate)
    print(json.dumps({k: report[k] for k in ("verdict", "rejected_at", "reasons")}, indent=1))
    return 0 if report["verdict"] == "accepted_for_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
