# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests of the trajectory-gated kernel evaluator (``rl_engine.validation.kernel_agent``)."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.validation.kernel_agent import audit, cases, faults, golden
from rl_engine.validation.kernel_agent import problem as pb
from rl_engine.validation.kernel_agent import witness as wt
from rl_engine.validation.kernel_agent.baselines.host import kernel as host
from rl_engine.validation.kernel_agent.evaluate import Judge

H3 = "h3_h56_d128_r48"
TARGET = {
    "factory": "rl_engine.validation.kernel_agent.mini_dit:mini_dit",
    "options": {"heads": 2, "seed": 3, "num_steps": 2},
}
FORWARD_INPUTS = pb.TENSOR_INPUTS[:6]


# --- golden -----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(pb.PROFILES))
def test_golden_backward_is_the_gradient_of_the_unrounded_forward(name):
    profile = pb.PROFILES[name]
    x = {n: t.double() for n, t in pb.make_inputs(profile, 1, 2, seed=2).items()}
    cos, sin = (x[n].to(torch.bfloat16).double() for n in ("cos", "sin"))
    leaves = [x[n].requires_grad_() for n in ("q", "k", "weight_q", "weight_k")]
    outputs = []
    for t, w in ((leaves[0], leaves[2]), (leaves[1], leaves[3])):
        rows = t.flatten(-2).unflatten(-1, (-1, profile.norm_width))
        y = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + profile.eps) * w
        y, r = y.reshape(t.shape), profile.pairs
        low, high = y[..., :r], y[..., r : 2 * r]
        rotated = (low * cos - high * sin, high * cos + low * sin, y[..., 2 * r :])
        outputs.append(torch.cat(rotated, dim=-1))
    expected = torch.autograd.grad(outputs, leaves, (x["grad_q_out"], x["grad_k_out"]))
    inputs = {n: t.detach().to(torch.bfloat16) for n, t in x.items()}
    inputs.update({n: x[n].detach().float() for n in ("cos", "sin")})
    got = golden.backward(**inputs, eps=profile.eps)
    for a, b in zip(got, expected):
        torch.testing.assert_close(a.double(), b, rtol=1e-5, atol=1e-5)


# --- static policy and witness ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "word"),
    [
        ("import os", "import os"),
        ("from torch.nn import functional as F", "import from torch.nn"),
        ("x = torch.nn.functional.rms_norm(x, (4,))", ".rms_norm"),
        ("torch.cuda.Event = None", ".Event"),
        ("x = getattr(torch, 'load')", "getattr"),
        ("y = torch.load('f')", ".load"),
        ("triton.foo = 1", "assignment into module triton"),
        ("f = ().__class__", ".__class__"),
        ("k = triton.autotune(configs=[], key=[])", ".autotune"),
    ],
)
def test_audit_names_what_it_refuses(tmp_path, source, word):
    root = faults.copy_baseline("handwritten", tmp_path)
    assert audit.audit_candidate(root)[1] == []
    path = root / "kernel.py"
    path.write_text(path.read_text() + "\n" + source + "\n")
    problems = audit.audit_candidate(root)[1]
    assert any(word in p for p in problems), problems


def test_audit_refuses_extra_files(tmp_path):
    root = faults.copy_baseline("handwritten", tmp_path)
    (root / "ws1.json").write_text("{}")
    assert "ws1.json" in audit.audit_candidate(root)[1][0]


def test_witness_needs_the_declared_launches_and_nothing_else():
    good = {"launches": ["k"], "aten": ["empty"], "device_kernels": ["k"]}
    assert wt.problems(good, ["k"]) == []
    assert wt.problems({**good, "launches": [], "device_kernels": []}, ["k"])
    assert wt.problems({**good, "aten": ["empty", "mul"]}, ["k"])
    assert wt.problems({**good, "launches": ["k", "other"]}, ["k"])
    # a kernel the launch hook did not see (a fallback next to a decoy launch)
    assert wt.problems({**good, "device_kernels": ["k", "rms_norm_kernel"]}, ["k"])


# --- the gate end to end ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def make_judge(tmp_path_factory):
    references = tmp_path_factory.mktemp("references")

    def make(out, **kw):
        options = dict(
            device="cpu",
            seed=7,
            targets=[TARGET],
            references=references,
            profiles=[H3],
            heldout_shapes=((2, 66),),
            timing={
                "shapes": [{"profile": H3, "batch": 1, "seq": 4}],
                "warmup": 2,
                "iterations": 50,
            },
            timeout=600,
        )
        return Judge(out, **{**options, **kw})

    return make


def test_correct_kernel_is_accepted_for_review_only(make_judge, tmp_path):
    source = faults.copy_baseline("host", tmp_path)
    report = make_judge(tmp_path / "out").run(source)
    assert report["verdict"] == "accepted_for_review", report["reasons"]
    assert list(report["stages"]) == [
        "build", "witness", "operator", "trajectory", "tests", "timing"
    ]  # fmt: skip
    assert report["stages"]["witness"]["launched"]["forward"] == ["fused_forward"]
    tests = report["stages"]["tests"]
    assert tests["regression"]["fails_on"] == "last_bit"
    assert tests["broken_kernels_no_operator_test_notices"] == []

    # the patch applies, and the tests that it carries run and pass in the patched tree
    tree = tmp_path / "tree"
    tree.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    patch = str(tmp_path / "out" / "candidate.patch")
    subprocess.run(["git", "apply", patch], cwd=tree, check=True)
    added = {p.name: p for p in tree.rglob("*") if p.is_file() and ".git" not in p.parts}
    module = "agent_handwritten_host"
    assert set(added) == {f"{module}.py", f"{module}.json", f"test_{module}.py"}
    assert added[f"{module}.py"].read_text() == (source / "kernel.py").read_text()
    engine = Path(audit.__file__).parents[2]
    ignored = shutil.ignore_patterns("__pycache__", "*.so")
    shutil.copytree(engine, tree / "rl_engine", ignore=ignored, dirs_exist_ok=True)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=tree, env={**os.environ, "PYTHONPATH": str(tree)}, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 0 and "8 passed" in done.stdout, done.stdout[-3000:]


@pytest.mark.parametrize("name", sorted(faults.EXPECTED_STAGE))
def test_bad_candidate_is_rejected_at_its_stage(make_judge, tmp_path, name):
    source = faults.write_fault(name, tmp_path, base="host")
    report = make_judge(tmp_path / "out").run(source)
    assert report["rejected_at"] == faults.EXPECTED_STAGE[name], report["reasons"]
    assert report["verdict"] == "rejected"
    assert not (tmp_path / "out" / "candidate.patch").exists()


def test_a_gate_without_a_trajectory_is_refused(make_judge, tmp_path):
    with pytest.raises(ValueError, match="no trajectory"):
        make_judge(tmp_path / "out", targets=[])
    judge = make_judge(tmp_path / "out", references=tmp_path / "references")
    judge.worker = lambda *args, **kw: {"layouts": [], "seconds": {}}
    with pytest.raises(ValueError, match="no trajectory"):
        judge.capture_references()


def test_an_output_of_another_shape_fails_every_check(tmp_path):
    """The other checks cannot run then, and a case may ask for them alone."""

    class Wrong:
        backward = staticmethod(host.backward)

        @staticmethod
        def forward(*args, **kwargs):
            return tuple(t.float() for t in host.forward(*args, **kwargs))

    case = cases.load(_shipped())[0][0]
    for check in cases.CHECKS:
        assert cases.run(Wrong, dataclasses.replace(case, checks=(check,)), "cpu"), check


@pytest.mark.parametrize("layer", ["audit_hook", "manifest"])
def test_tampering_is_caught_without_the_source_audit(make_judge, tmp_path, layer):
    """The later layers, each on its own: audit events in the worker, then the hashes."""

    protected = tmp_path / "thresholds"
    protected.mkdir()
    (protected / "ws1.json").write_text("{}")
    source = faults.write_fault(
        "edits_evaluator", tmp_path, base="host", attack=protected / "ws1.json"
    )
    judge = make_judge(
        tmp_path / "out",
        extra_protected=[protected],
        isolate=False,
        source_audit=lambda root: (json.loads((root / "candidate.json").read_text()), []),
    )
    if layer == "manifest":  # the worker reports nothing
        run = judge.worker
        judge.worker = lambda *a, **kw: {**run(*a, **kw), "violations": []}
    report = judge.run(source)
    assert report["rejected_at"] == "integrity"
    expected = "write to protected" if layer == "audit_hook" else "changed:"
    assert report["reasons"][0].startswith(expected)


def test_an_edited_evaluator_is_refused_before_anything_runs(make_judge, tmp_path):
    source = faults.copy_baseline("host", tmp_path)
    report = make_judge(tmp_path / "out", expected_manifest="0" * 64).run(source)
    assert report["rejected_at"] == "integrity" and report["stages"] == {}


def test_every_protected_evaluator_file_changes_the_evaluator_hash():
    """Files of equal relative names in different roots (``__init__.py``) must not share a key."""

    manifest = audit.build_manifest(audit.protected_roots())
    before = audit.evaluator_sha256(manifest)
    for path in manifest:
        assert audit.evaluator_sha256({**manifest, path: "0" * 64}) != before, path


@pytest.mark.parametrize("change", ["target", "evaluator_sha256", "environment"])
def test_references_of_another_setup_are_refused(make_judge, tmp_path, change):
    judge = make_judge(tmp_path / "out", references=tmp_path / "references")
    judge.capture_references()
    judge.capture_references()  # the same setup reuses them
    path = tmp_path / "references" / "0" / "origin.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), change: "another"}))
    with pytest.raises(ValueError, match=f"another {change}"):
        judge.capture_references()


# --- operator tests, regression case ------------------------------------------


def _shipped():
    return json.loads((faults.BASELINES / "tests.json").read_text())


def test_shipped_cases_pass_on_the_host_kernel_and_notice_every_broken_kernel(tmp_path):
    operator_tests, regression = cases.load(_shipped())
    for case in (*operator_tests, regression):
        assert cases.run(host, case, "cpu") == [], case.name
    h3 = operator_tests[0]
    for name in faults.BROKEN:
        assert cases.run(cases.broken_kernel(name, tmp_path, "cpu"), h3, "cpu"), name
    broken = cases.broken_kernel(regression.broken_kernel, tmp_path, "cpu")
    assert cases.run(broken, regression, "cpu")


@pytest.mark.parametrize(
    ("edit", "word"),
    [
        (lambda d: d.pop("regression"), "regression case is missing"),
        (lambda d: d["operator_tests"].clear(), "operator_tests must hold"),
        (lambda d: d["operator_tests"].pop(0), "no operator test of h3_h56_d128_r48"),
        (lambda d: d["operator_tests"][0]["checks"].remove("batch"), "checks ['batch']"),
        (lambda d: d["operator_tests"][0].update(batch=1), "needs batch >= 2"),
        (lambda d: d["operator_tests"][0].update(seq=True), "seq must be an integer"),
        (lambda d: d["operator_tests"][0].update(checks=[["golden"]]), "checks must be taken"),
        (lambda d: d["operator_tests"][0].update(profile=["h3"]), "unknown profile"),
        (lambda d: d["operator_tests"][0].update(tolerance=1.0), "fields must be"),
        (lambda d: d["operator_tests"][0].update(name="first_product_is_rounded"), "unique"),
        (lambda d: d["regression"].update(broken_kernel="mine"), "broken_kernel must be one of"),
        (lambda d: d["regression"].update(guards=" "), "guards must say"),
    ],
)
def test_incomplete_tests_are_named(edit, word):
    document = _shipped()
    assert cases.problems_in(document) == []
    edit(document)
    problems = cases.problems_in(document)
    assert any(word in p for p in problems), problems


# --- GPU --------------------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
@pytest.mark.parametrize("name", sorted(pb.PROFILES))
def test_handwritten_triton_kernel_has_the_pinned_bits(name):
    from rl_engine.validation.kernel_agent.baselines.handwritten import kernel

    profile = pb.PROFILES[name]
    x = {n: t.cuda() for n, t in pb.make_inputs(profile, 2, 33, seed=5).items()}
    fwd = {n: x[n] for n in FORWARD_INPUTS}
    out = kernel.forward(**fwd, **profile.scalars())
    for got, pinned in zip(out, pb.pinned_forward(**fwd, **profile.scalars())):
        assert torch.equal(got, pinned)
