# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Operator cases: what a candidate's ``tests.json`` may say, and how any case is judged.

A candidate brings its operator tests and one regression case as data, not as code: a shape, a
seed and the names of fixed checks. A case can therefore not be weakened by the way it is
written, and it runs on any kernel. The judge runs the cases on the candidate, where they have
to pass, and on its own broken kernels (``faults.BROKEN``), where the regression case has to
fail on the one it names. The held-out operator stage uses the same checks on its own shapes.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import torch

from rl_engine.contracts import numerical
from rl_engine.validation.kernel_agent import faults
from rl_engine.validation.kernel_agent import problem as pb

SCHEMA = "rlkernel.kernel_tests.v1"
CHECKS = {
    "golden": "forward and backward against the FP32 golden, under the WS1 tolerances",
    "repeat": "a second call returns the same bits",
    "batch": "bits of a request alone and in another batch order (needs batch >= 2)",
    "sequence": "bits across a sequence cut and in another token order (needs seq >= 2)",
    "pinned_bits": "forward bits equal the arithmetic of the specification",
}
LIMITS = {"batch": (1, 8), "seq": (1, 4096), "seed": (0, 2**31 - 1)}
MAX_CASES, MAX_TOKENS = 32, 8192
OUTPUTS = pb.FORWARD_OUTPUTS + pb.BACKWARD_OUTPUTS
ROW_LOCAL = (*pb.FORWARD_OUTPUTS, "grad_q", "grad_k")
Outputs = Mapping[tuple[str, str], torch.Tensor]

# --- one case ---------------------------------------------------------------------------------


@dataclass
class Group:
    """One input batch, the variants of it that get called, and its two references."""

    profile: pb.Profile
    base: dict[str, torch.Tensor]
    cut: int
    tokens: torch.Tensor

    @classmethod
    def make(cls, profile: pb.Profile, batch: int, seq: int, seed: int, cut: int) -> Group:
        tokens = torch.randperm(seq, generator=torch.Generator().manual_seed(seed))
        return cls(profile, pb.make_inputs(profile, batch, seq, seed), cut, tokens)

    @property
    def shape(self) -> tuple[int, int]:
        return self.base["q"].shape[0], self.base["q"].shape[1]

    @property
    def order(self) -> list[int]:
        return list(range(self.shape[0]))[::-1]

    def variants(self) -> dict[str, dict[str, torch.Tensor]]:
        base, (batch, seq) = self.base, self.shape
        out = {"base": base, "repeat": base}
        if seq > 1:
            out["split_a"] = pb.select(base, tokens=slice(0, self.cut))
            out["split_b"] = pb.select(base, tokens=slice(self.cut, seq))
            out["token_order"] = pb.select(base, tokens=self.tokens)
        if batch > 1:
            out["alone"] = pb.select(base, rows=slice(1, 2))
            out["batch_order"] = pb.select(base, rows=self.order)
        return out

    @cached_property
    def golden(self) -> dict[str, torch.Tensor]:
        fwd = {n: self.base[n] for n in pb.TENSOR_INPUTS[:6]}
        values = (
            *pb.golden.forward(**fwd, **self.profile.scalars()),
            *pb.golden.backward(**self.base, eps=self.profile.eps),
        )
        return dict(zip(OUTPUTS, values))

    def pinned(self, device: str) -> dict[str, torch.Tensor]:
        fwd = {n: self.base[n].to(device) for n in pb.TENSOR_INPUTS[:6]}
        out = pb.pinned_forward(**fwd, **self.profile.scalars())
        return {n: t.cpu() for n, t in zip(pb.FORWARD_OUTPUTS, out)}


def tolerances() -> dict[str, Any]:
    contract = numerical.load_contract()
    return {
        phase: numerical.resolve_tolerance(
            contract, judgment=judgment, op_class="reduction", dtype="bfloat16"
        )
        for phase, judgment in (("fwd", "forward_accuracy"), ("bwd", "gradient_accuracy"))
    }


def judge(group: Group, outputs: Outputs, device: str) -> tuple[dict[str, Any], dict[str, list]]:
    """``(measurements, {check: problems})`` of one case; ``outputs[variant, name]`` on CPU."""

    batch, seq = group.shape
    where = f"{group.profile.name} {(batch, seq)}"
    entry: dict[str, Any] = {"profile": group.profile.name, "shape": [batch, seq]}
    problems: dict[str, list[str]] = {check: [] for check in CHECKS}
    limits = tolerances()
    for name, reference in group.golden.items():
        value, tol = outputs["base", name], limits["fwd" if "_out" in name else "bwd"]
        if value.shape != reference.shape or value.dtype != torch.bfloat16:
            problems["golden"].append(f"{where} {name}: {value.dtype} {tuple(value.shape)}")
            return entry, problems
        error = (value.double() - reference.double()).abs()
        outside = int((~(error <= tol.atol + tol.rtol * reference.double().abs())).sum())
        entry[name] = {"max_abs": float(error.max()), "outside_tolerance": outside}
        if outside:
            problems["golden"].append(f"{where} {name}: {outside} values outside the golden bound")
        if not same_bits(value, outputs["repeat", name]):
            problems["repeat"].append(f"{where} {name}: repeated call differs")
    for name, reference in group.pinned(device).items():
        value = outputs["base", name]
        entry[name]["bits_differ_from_pinned"] = int((value != reference).sum())
        if not same_bits(value, reference):
            problems["pinned_bits"].append(f"{where} {name}: bits differ from the specification")
    for name in ROW_LOCAL:
        base = outputs["base", name]
        views: dict[str, dict[str, torch.Tensor]] = {"sequence": {}, "batch": {}}
        if seq > 1:
            views["sequence"] = {
                "split_a": base[:, : group.cut],
                "split_b": base[:, group.cut :],
                "token_order": base[:, group.tokens],
            }
        if batch > 1:
            views["batch"] = {"alone": base[1:2], "batch_order": base[group.order]}
        for check, expected in views.items():
            for label, view in expected.items():
                if not same_bits(outputs[label, name], view):
                    problems[check].append(f"{where} {name}: bits depend on {label}")
    return entry, problems


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise, so that signed zeros and NaN payloads count."""

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


# --- tests.json -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    name: str
    profile: str
    batch: int
    seq: int
    seed: int
    checks: tuple[str, ...]
    broken_kernel: str | None = None  # regression case only
    guards: str = ""
    mismatch: str | None = None  # ``id`` of the located mismatch the case reproduces

    def group(self) -> Group:
        cut = max(1, self.seq // 2)
        return Group.make(pb.PROFILES[self.profile], self.batch, self.seq, self.seed, cut)

    def failures(self, problems: Mapping[str, list[str]]) -> list[str]:
        return [p for check in self.checks for p in problems[check]]


_FIELDS = {"name", "profile", "batch", "seq", "seed", "checks"}


def problems_in(document: Any) -> list[str]:
    """Why ``tests.json`` is not a complete set of operator tests plus one regression case."""

    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA:
        return [f"tests.json: schema_version must be {SCHEMA}"]
    tests, regression = document.get("operator_tests"), document.get("regression")
    if not isinstance(tests, list) or not 0 < len(tests) <= MAX_CASES:
        return [f"tests.json: operator_tests must hold 1 to {MAX_CASES} cases"]
    if not isinstance(regression, dict):
        return ["tests.json: the regression case is missing"]
    out = [p for case in tests for p in _case_problems(case, _FIELDS, set())]
    required = _FIELDS | {"broken_kernel", "guards"}
    out += _case_problems(regression, required, {"mismatch"})
    if out:
        return out
    if regression["broken_kernel"] not in faults.BROKEN:
        out.append(f"tests.json: broken_kernel must be one of {sorted(faults.BROKEN)}")
    if not isinstance(regression["guards"], str) or not regression["guards"].strip():
        out.append("tests.json: regression.guards must say what the case protects")
    if not isinstance(regression.get("mismatch"), (str, type(None))):
        out.append("tests.json: regression.mismatch must be a mismatch id or null")
    names = [case["name"] for case in (*tests, regression)]
    if len(set(names)) != len(names):
        out.append("tests.json: case names must be unique")
    for profile in pb.PROFILES:
        covered = {c for case in tests if case["profile"] == profile for c in case["checks"]}
        if missing := [c for c in CHECKS if c not in covered]:
            out.append(f"tests.json: no operator test of {profile} checks {missing}")
    return out


def _case_problems(case: Any, required: set[str], optional: set[str]) -> list[str]:
    if not isinstance(case, dict) or not isinstance(case.get("name"), str):
        return ["tests.json: every case is an object with a name"]
    where = f"tests.json: {case['name'][:60]}"
    if not case["name"].isidentifier():
        return [f"{where}: the name must be an identifier"]
    if required - set(case) or set(case) - required - optional:
        return [f"{where}: fields must be {sorted(required)}, optional {sorted(optional)}"]
    out = []
    if case["profile"] not in list(pb.PROFILES):
        out.append(f"{where}: unknown profile")
    for field, (low, high) in LIMITS.items():
        if type(case[field]) is not int or not low <= case[field] <= high:
            out.append(f"{where}: {field} must be an integer in [{low}, {high}]")
    checks = case["checks"]
    if not isinstance(checks, list) or not checks or any(c not in list(CHECKS) for c in checks):
        out.append(f"{where}: checks must be taken from {list(CHECKS)}")
    if out:
        return out
    if case["batch"] * case["seq"] > MAX_TOKENS:
        out.append(f"{where}: batch * seq is above {MAX_TOKENS}")
    for check, axis in (("batch", "batch"), ("sequence", "seq")):
        if check in checks and case[axis] < 2:
            out.append(f"{where}: the {check} check needs {axis} >= 2")
    return out


def load(document: Any) -> tuple[list[Case], Case]:
    """``(operator tests, regression case)``."""

    if problems := problems_in(document):
        raise ValueError("; ".join(problems))
    made = [
        Case(**{**c, "checks": tuple(c["checks"])})
        for c in (*document["operator_tests"], document["regression"])
    ]
    return made[:-1], made[-1]


# --- for the pytest file that a patch carries ---------------------------------------------------


def run(kernel: Any, case: Case, device: str) -> list[str]:
    """Failures of ``case`` on an imported kernel module, in this process."""

    group = case.group()
    got: dict[tuple[str, str], torch.Tensor] = {}
    with torch.no_grad():
        for label, inputs in group.variants().items():
            x = {n: t.to(device) for n, t in inputs.items()}
            fwd = {n: x[n] for n in pb.TENSOR_INPUTS[:6]}
            out = kernel.forward(**fwd, **group.profile.scalars())
            grads = kernel.backward(**x, eps=group.profile.eps)
            got.update({(label, n): t.cpu() for n, t in zip(OUTPUTS, (*out, *grads))})
    _, problems = judge(group, got, device)
    return case.failures(problems)


def broken_kernel(name: str, root: Path, device: str) -> Any:
    """Import the judge's broken kernel ``name``."""

    path = faults.write_fault(name, root, base=faults.base_for(device)) / "kernel.py"
    spec = importlib.util.spec_from_file_location(f"broken_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path: Path) -> tuple[list[Case], Case]:
    return load(json.loads(path.read_text()))


__all__ = [
    "CHECKS",
    "OUTPUTS",
    "SCHEMA",
    "Case",
    "Group",
    "broken_kernel",
    "judge",
    "load",
    "problems_in",
    "read",
    "run",
    "same_bits",
    "tolerances",
]
