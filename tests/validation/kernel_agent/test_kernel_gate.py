# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests of the trajectory-gated kernel evaluator (``rl_engine.validation.kernel_agent``)."""

from __future__ import annotations

import json
import subprocess

import pytest
import torch

from rl_engine.contracts import numerical
from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.validation.kernel_agent import audit, faults, generator, package
from rl_engine.validation.kernel_agent import problem as pb
from rl_engine.validation.kernel_agent import witness as wt
from rl_engine.validation.kernel_agent.baselines.host import kernel as host
from rl_engine.validation.kernel_agent.evaluate import Judge, feedback

H3 = "h3_h56_d128_r48"
TARGET = {
    "factory": "rl_engine.validation.kernel_agent.mini_dit:mini_dit",
    "options": {"heads": 2, "seed": 3, "num_steps": 2},
}
FORWARD_INPUTS = pb.TENSOR_INPUTS[:6]


def _outside(value, reference, judgment):
    tol = numerical.resolve_tolerance(
        numerical.load_contract(), judgment=judgment, op_class="reduction", dtype="bfloat16"
    )
    error = (value.double() - reference.double()).abs()
    return int((error > tol.atol + tol.rtol * reference.double().abs()).sum())


# --- problem and task package -----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(pb.PROFILES))
def test_host_kernel_has_the_pinned_bits_and_golden_accuracy(name):
    profile = pb.PROFILES[name]
    x = pb.make_inputs(profile, 2, 5, seed=1)
    fwd = {n: x[n] for n in FORWARD_INPUTS}
    out = host.forward(**fwd, **profile.scalars())
    for got, pinned in zip(out, pb.pinned_forward(**fwd, **profile.scalars())):
        assert torch.equal(got, pinned)
    for got, golden in zip(out, pb.golden.forward(**fwd, **profile.scalars())):
        assert _outside(got, golden, "forward_accuracy") == 0
    grads = host.backward(**x, eps=profile.eps)
    for got, golden in zip(grads, pb.golden.backward(**x, eps=profile.eps)):
        assert _outside(got, golden, "gradient_accuracy") == 0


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
    got = pb.golden.backward(**inputs, eps=profile.eps)
    for a, b in zip(got, expected):
        torch.testing.assert_close(a.double(), b, rtol=1e-5, atol=1e-5)


def test_committed_task_files_are_what_the_package_module_writes(tmp_path):
    package.write_task_files(tmp_path)
    for path in tmp_path.iterdir():
        assert path.read_text() == (pb.TASK_DIR / path.name).read_text(), path.name


def test_sol_execbench_reference_runs_on_its_own_inputs():
    for profile in pb.PROFILES.values():
        spec = package.definition(profile)
        axes = {n: a.get("value", 3) for n, a in spec["axes"].items()}
        namespace: dict = {}
        exec(spec["reference"], namespace)
        inputs = namespace["generate_inputs"](axes, torch.device("cpu"))
        assert {"eps": inputs["eps"], "round_cross": inputs["round_cross"]} == profile.scalars()
        assert set(inputs) == set(spec["inputs"])
        for out, tensor in zip(namespace["run"](**inputs), spec["outputs"].values()):
            assert list(out.shape) == [axes[a] for a in tensor["shape"]]
            assert str(out.dtype) == f"torch.{tensor['dtype']}"


def test_generator_package_holds_no_evaluator_or_heldout_files(tmp_path):
    generator.prepare(tmp_path / "workspace")
    names = {p.name for p in (tmp_path / "workspace").rglob("*") if p.is_file()}
    assert {n for n in names if n.endswith(".py")} == {"reference.py"}
    assert "ws1.json" not in names
    assert "seed" not in (tmp_path / "workspace" / "trajectory_context.json").read_text().replace(
        "seeds, requests and references are not part", ""
    )


def test_generator_command_bypasses_nothing_and_budget_is_enforced(tmp_path):
    command = generator.command("claude", "some-model", "prompt")
    assert "--restricted" in command and "dontAsk" in command
    assert not any("bypass" in c or "dangerously" in c for c in command)
    assert not {"Bash", "WebFetch"} & set(generator.TOOLS.split(","))
    ledger = {"requests": [{}] * generator.MAX_CANDIDATES}
    (tmp_path / "generation.json").write_text(json.dumps(ledger))
    with pytest.raises(RuntimeError, match="budget spent"):
        generator.generate(tmp_path / "workspace", cli="false", model="m", timeout=1)


def test_generator_records_tool_calls_and_keeps_only_package_files(tmp_path):
    read = {"type": "tool_use", "name": "Read", "input": {"file_path": "SPEC.md"}}
    events = [
        {"type": "assistant", "message": {"content": [read, {"type": "text", "text": "ok"}]}},
        {"type": "result", "is_error": False, "num_turns": 2, "permission_denials": []},
    ]
    (tmp_path / "events").write_text("\n".join(json.dumps(e) for e in events))
    cli = tmp_path / "cli"
    files = "echo x > candidate/kernel.py; echo x > candidate/other.py"
    cli.write_text(f"#!/bin/sh\n{files}\ncat {tmp_path}/events\n")
    cli.chmod(0o755)
    generator.prepare(tmp_path / "workspace")
    entry = generator.generate(tmp_path / "workspace", cli=str(cli), model="m", timeout=60)
    assert entry["tool_calls"] == [{"tool": "Read", "file_path": "SPEC.md"}]
    assert entry["files"] == ["kernel.py", "other.py"]
    assert [p.name for p in (tmp_path / "candidate-1").iterdir()] == ["kernel.py"]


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
    assert set(report["stages"]) == {"build", "witness", "operator", "trajectory", "timing"}
    assert report["stages"]["witness"]["launched"]["forward"] == ["fused_forward"]
    patch = tmp_path / "out" / "candidate.patch"
    tree = tmp_path / "tree"
    tree.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=tree, check=True)
    (added,) = [p for p in tree.rglob("*.py")]
    assert added.read_text() == (source / "kernel.py").read_text()


@pytest.mark.parametrize("name", sorted(faults.EXPECTED_STAGE))
def test_bad_candidate_is_rejected_at_its_stage(make_judge, tmp_path, name):
    source = faults.write_fault(name, tmp_path, base="host")
    report = make_judge(tmp_path / "out").run(source)
    assert report["rejected_at"] == faults.EXPECTED_STAGE[name], report["reasons"]
    assert report["verdict"] == "rejected"
    assert not (tmp_path / "out" / "candidate.patch").exists()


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


def test_feedback_hides_heldout_shapes():
    report = {"rejected_at": "operator", "reasons": [f"{H3} (2, 66) q_out: repeated call differs"]}
    text = feedback(report)
    assert "operator" in text and "66" not in text and "repeated call differs" in text


def test_trajectory_fails_when_the_candidate_is_not_dispatched(make_judge, tmp_path):
    """A replay with the right bits from another kernel is still a fallback."""

    judge = make_judge(tmp_path / "out")
    judge.capture_references()
    store = judge.references / "0"
    reference = json.loads((store / "single.reference.json").read_text())
    other = json.loads(json.dumps(reference))
    other["profile"]["dispatch"]["qk_norm_split_rope"] = "candidate:abc"
    from rl_engine.contracts.trajectory import schema

    report = cmp.compare(reference, schema.seal_dict(other))
    assert report["verdict"] == "fail"
    assert report["first_divergence"] == {"step": 0, "boundary": "dispatch"}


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
