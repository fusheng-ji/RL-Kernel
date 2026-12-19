# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The judge: fixed stages, first failure rejects, nothing is merged.

``build -> witness -> operator -> trajectory -> timing``, with the integrity manifest checked
before the first stage and after every stage. Candidate code never runs in this process. It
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
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from rl_engine.contracts import numerical
from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.validation.kernel_agent import audit
from rl_engine.validation.kernel_agent import problem as pb
from rl_engine.validation.kernel_agent import witness as wt

STAGES = ("integrity", "build", "witness", "operator", "trajectory", "timing")
BASELINES = Path(__file__).parent / "baselines"
ROW_LOCAL = (*pb.FORWARD_OUTPUTS, "grad_q", "grad_k")
PATCH_DIR = "rl_engine/backends/shared/triton/rope"

# held-out (batch, seq) per profile; the generator sees other shapes and other values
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
        """Sealed reference trajectories with the pinned arithmetic, once per directory."""

        for i, target in enumerate(self.targets):
            store = self.references / str(i)
            if (store / "record.json").exists():
                if json.loads((store / "target.json").read_text()) != target:
                    raise ValueError(f"{store} holds references of another target")
                continue
            record = self.worker(
                f"reference-{i}",
                {"mode": "trajectory", "target": target, "references": str(store)},
                trusted=True,
            )
            if "error" in record:
                raise RuntimeError(f"reference capture failed: {record['error']}")
            (self.out / f"reference-{i}" / "target.json").write_text(json.dumps(target))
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

    def plan_calls(self) -> tuple[list, dict[str, Any], list[dict[str, Any]]]:
        """Anonymous shuffled calls plus, for the judge only, what each one is."""

        rng = random.Random(self.seed)
        inputs: dict[str, Any] = {}
        calls: list[dict[str, Any]] = []
        groups = []
        for p_index, name in enumerate(self.profiles):
            profile = pb.PROFILES[name]
            for s_index, (batch, seq) in enumerate(self.heldout_shapes):
                seed = self.seed * 1000 + p_index * 10 + s_index
                base = pb.make_inputs(profile, batch, seq, seed)
                cut = rng.randrange(1, seq)
                order = list(range(batch))[::-1]
                tokens = torch.randperm(seq, generator=torch.Generator().manual_seed(seed))
                variants: dict[str, Any] = {
                    "base": base,
                    "repeat": base,
                    "split_a": pb.select(base, tokens=slice(0, cut)),
                    "split_b": pb.select(base, tokens=slice(cut, seq)),
                    "token_order": pb.select(base, tokens=tokens),
                }
                if batch > 1:
                    variants["alone"] = pb.select(base, rows=slice(1, 2))
                    variants["batch_order"] = pb.select(base, rows=order)
                ids = {}
                for label, x in variants.items():
                    key = f"{rng.getrandbits(48):012x}"
                    ids[label] = key
                    calls.append({"id": key, "scalars": profile.scalars()})
                    inputs.update({f"{key}.{n}": t.contiguous() for n, t in x.items()})
                groups.append(
                    {"profile": name, "shape": [batch, seq], "ids": ids, "base": base,
                     "cut": cut, "order": order, "tokens": tokens}
                )  # fmt: skip
        rng.shuffle(calls)
        # safetensors refuses shared storage ("repeat" is the same tensors as "base")
        return calls, {n: t.clone() for n, t in inputs.items()}, groups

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

    def operator(self, groups: list[dict[str, Any]]) -> dict[str, Any]:
        got = load_file(str(self.out / "operator" / "op.safetensors"))
        contract = numerical.load_contract()
        tolerances = {
            phase: numerical.resolve_tolerance(
                contract, judgment=judgment, op_class="reduction", dtype="bfloat16"
            )
            for phase, judgment in (("fwd", "forward_accuracy"), ("bwd", "gradient_accuracy"))
        }
        problems, entries = [], []
        for group in groups:
            profile, ids = pb.PROFILES[group["profile"]], group["ids"]
            where = f"{group['profile']} {tuple(group['shape'])}"
            x = group["base"]

            def output(label, name, ids=ids):
                return got[f"{ids[label]}.{name}"]

            fwd = {n: x[n] for n in pb.TENSOR_INPUTS[:6]}
            golden = dict(
                zip(
                    pb.FORWARD_OUTPUTS + pb.BACKWARD_OUTPUTS,
                    (
                        *pb.golden.forward(**fwd, **profile.scalars()),
                        *pb.golden.backward(**x, eps=profile.eps),
                    ),
                )
            )
            on_device = {n: t.to(self.device) for n, t in fwd.items()}
            pinned = pb.pinned_forward(**on_device, **profile.scalars())
            entry: dict[str, Any] = {"profile": group["profile"], "shape": group["shape"]}
            for name, reference in golden.items():
                value, tol = output("base", name), tolerances["fwd" if "_out" in name else "bwd"]
                if value.shape != reference.shape or value.dtype != torch.bfloat16:
                    raise Rejected("operator", [f"{where} {name}: {value.dtype} {value.shape}"])
                error = (value.double() - reference.double()).abs()
                bound = tol.atol + tol.rtol * reference.double().abs()
                outside = int((~(error <= bound)).sum())
                entry[name] = {"max_abs": float(error.max()), "outside_tolerance": outside}
                if outside:
                    problems.append(f"{where} {name}: {outside} values outside the golden bound")
                if not _same(value, output("repeat", name)):
                    problems.append(f"{where} {name}: repeated call differs")
            for name, reference in zip(pb.FORWARD_OUTPUTS, pinned):
                entry[name]["bits_differ_from_pinned"] = int(
                    (output("base", name) != reference.cpu()).sum()
                )
            for name in ROW_LOCAL:
                base, cut = output("base", name), group["cut"]
                views = {
                    "split_a": base[:, :cut],
                    "split_b": base[:, cut:],
                    "token_order": base[:, group["tokens"]],
                    "alone": base[1:2],
                    "batch_order": base[group["order"]],
                }
                for label, expected in views.items():
                    if label in ids and not _same(output(label, name), expected):
                        problems.append(f"{where} {name}: bits depend on {label}")
            entries.append(entry)
        if problems:
            raise Rejected("operator", problems)
        return {
            "tolerances": {k: [t.atol, t.rtol] for k, t in tolerances.items()},
            "cases": entries,
        }

    def trajectory(self, sandbox: Path) -> dict[str, Any]:
        strict = cmp.resolve_strict_tolerance("reduction", "bfloat16")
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
                        ref, got, tolerance=strict, mode=mode,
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

    def time_arms(self, sandbox: Path) -> dict[str, Any]:
        arms: dict[str, dict[str, Any]] = {"candidate": self._who(sandbox), "eager": {}}
        if self.device == "cuda":
            for name in ("handwritten", "autotune"):
                arms[name] = {"candidate": str(BASELINES / name), "candidate_id": name}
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
        evaluator = audit.manifest_sha256(
            {str(Path(p).relative_to(r)): h for r in self.roots[:3]
             for p, h in self.manifest.items() if Path(p).is_relative_to(r)}
        )  # fmt: skip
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
        (self.out / "report.md").write_text(render(report))
        if report["verdict"] == "accepted_for_review":
            (self.out / "candidate.patch").write_text(review_patch(sandbox, manifest, report))
        return report


def _relative_manifest(root: Path) -> dict[str, str]:
    return {str(Path(p).relative_to(root)): h for p, h in audit.build_manifest([root]).items()}


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise, so that signed zeros and NaN payloads count."""

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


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


def review_patch(sandbox: Path, manifest: dict[str, Any], report: dict[str, Any]) -> str:
    """A patch that adds the kernel as a new, unregistered file. Applying it is a human's call."""

    path = f"{PATCH_DIR}/agent_{manifest['name']}.py"
    lines = (sandbox / "kernel.py").read_text().splitlines(keepends=True)
    body = "".join(difflib.unified_diff([], lines, "/dev/null", f"b/{path}"))
    note = (
        f"Unregistered kernel {report['candidate_id']} for review.\n"
        f"Gate: evaluator {report['evaluator_sha256'][:16]}, see report.json.\n\n"
    )
    return note + f"diff --git a/{path} b/{path}\nnew file mode 100644\n" + body


def render(report: dict[str, Any]) -> str:
    lines = [
        f"# Kernel gate: {report['candidate']}",
        "",
        f"- verdict: **{report['verdict']}**",
        f"- rejected at: {report['rejected_at'] or '-'}",
        f"- candidate: `{report['candidate_id']}`, evaluator `{report['evaluator_sha256'][:16]}`",
        f"- isolation: {report['isolation']}",
        "",
    ]
    lines += [f"- {r}" for r in report["reasons"][:20]]
    if timing := report["stages"].get("timing"):
        arms = ["candidate", "handwritten", "autotune", "eager"]
        lines += ["", "| shape | phase | " + " | ".join(f"{a} (ms)" for a in arms) + " |"]
        lines.append("|---" * (len(arms) + 2) + "|")
        for shape, row in timing["median_ms"].items():
            for phase, times in row.items():
                cells = [
                    f"{sum(times[a]) / len(times[a]):.3f}" if a in times else "NOT RUN"
                    for a in arms
                ]
                lines.append(f"| {shape} | {phase} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def feedback(report: dict[str, Any]) -> str:
    """What a generator may learn: the stage and the kind of failure, not held-out data."""

    if report["rejected_at"] is None:
        return "accepted for review"
    reasons = [
        re.sub(r"\(\d+, \d+\)", "(held-out shape)", str(r))[-900:] for r in report["reasons"]
    ]
    reasons = list(dict.fromkeys(reasons))[:8]
    return f"rejected at stage {report['rejected_at']}:\n" + "\n".join(f"- {r}" for r in reasons)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--heldout-seed-file", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True, help="JSON list of target specs")
    parser.add_argument("--expected-manifest")
    args = parser.parse_args()
    seed = int(args.heldout_seed_file.read_text())
    judge = Judge(
        args.out,
        device=args.device,
        seed=seed,
        targets=json.loads(args.targets.read_text()),
        references=args.references,
        expected_manifest=args.expected_manifest,
    )
    report = judge.run(args.candidate)
    print(json.dumps({k: report[k] for k in ("verdict", "rejected_at", "reasons")}, indent=1))
    return 0 if report["verdict"] == "accepted_for_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
