# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Build the task package: SOL-ExecBench / FlashInfer-Trace JSON, sidecar, visible fixtures.

``write_task_files`` produces the committed ``definition_*.json``, ``workload_*.jsonl`` and
``trajectory_context.json``. ``write_generator_package`` produces what a generator may see: those
files, the specification, the reference and visible fixtures. ``solution_json`` wraps a candidate
as a SOL-ExecBench solution. The schemas were written from the public documentation of
NVIDIA/SOL-ExecBench (Apache-2.0); no code was copied. Nothing here contacts any service.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from safetensors.torch import save_file

from rl_engine.contracts import numerical
from rl_engine.validation.kernel_agent import problem as pb

VISIBLE_SHAPES = ((1, 16), (2, 33), (1, 64))  # (batch, seq)
WORKLOAD_SHAPES = ((1, 16), (2, 33), (1, 64), (1, 1024), (2, 1024), (1, 4096))
OP_TYPE = "qk_norm_split_rope"

MISMATCH_SCHEMA = "rlkernel.located_mismatch.v1"
# field -> (accepted types, meaning)
MISMATCH_REQUIRED: dict[str, tuple[tuple[type, ...], str]] = {
    "schema_version": ((str,), MISMATCH_SCHEMA),
    "id": ((str,), "name of this mismatch; a regression case refers to it"),
    "step": ((int,), "first denoising step that differs, from 0"),
    "block": ((int, type(None)), "transformer block, from 0; null outside the blocks"),
    "operator": ((str,), "operator signature, such as qk_norm_split_rope"),
    "command": ((list,), "argument list that reproduces the mismatch"),
}
MISMATCH_OPTIONAL: dict[str, tuple[tuple[type, ...], str]] = {
    "direction": ((str,), "forward or backward"),
    "tensor": ((str,), "first differing output, such as q_out"),
    "mode": ((str,), "replay mode: forced or free_running"),
    "layout": ((str,), "batch layout of the replay"),
    "note": ((str,), "anything else a reader needs"),
}


def definition(profile: pb.Profile) -> dict[str, Any]:
    """One Definition per parameter set (equal constants are part of a Definition's identity)."""

    values = {
        "H": (profile.heads, "attention heads"),
        "D": (profile.head_dim, "channels per head"),
        "N": (profile.norm_width, "norm row width: D (per head) or H * D (whole projection)"),
        "R": (profile.pairs, "rotated channel pairs per head: (i, i + R)"),
        "T": (profile.table_heads, "heads with their own rotary table"),
    }
    axes: dict[str, Any] = {
        "B": {"type": "var", "description": "requests in the batch"},
        "S": {"type": "var", "description": "tokens per request"},
    }
    axes.update(
        {n: {"type": "const", "value": v, "description": d} for n, (v, d) in values.items()}
    )

    def tensor(shape: str, dtype: str = "bfloat16") -> dict[str, Any]:
        return {"shape": list(shape), "dtype": dtype}

    return {
        "name": f"{OP_TYPE}_fwd_bwd_{profile.name}",
        "op_type": OP_TYPE,
        "description": (
            "BI track. QK-RMSNorm followed by a split rotary embedding on q and k, forward and "
            "backward. Besides speed, q_out, k_out, grad_q and grad_k must be bitwise invariant "
            "across batch composition, batch order and sequence splits, and every output bitwise "
            f"repeatable. Parameters: {profile.evidence}."
        ),
        "axes": axes,
        "custom_inputs_entrypoint": "generate_inputs",
        "inputs": {
            "q": tensor("BSHD"),
            "k": tensor("BSHD"),
            "weight_q": tensor("N"),
            "weight_k": tensor("N"),
            "cos": tensor("STR", "float32"),
            "sin": tensor("STR", "float32"),
            "eps": {"shape": None, "dtype": "float32"},
            "round_cross": {"shape": None, "dtype": "bool"},
            "grad_q_out": tensor("BSHD"),
            "grad_k_out": tensor("BSHD"),
        },
        "outputs": {
            "q_out": tensor("BSHD"),
            "k_out": tensor("BSHD"),
            "grad_q": tensor("BSHD"),
            "grad_k": tensor("BSHD"),
            "grad_weight_q": tensor("N"),
            "grad_weight_k": tensor("N"),
        },
        "reference": (pb.TASK_DIR / "reference.py").read_text(),
    }


def workloads(profile: pb.Profile) -> list[dict[str, Any]]:
    tolerance = numerical.resolve_tolerance(
        numerical.load_contract(),
        judgment="forward_accuracy",
        op_class="reduction",
        dtype="bfloat16",
    )
    name = definition(profile)["name"]
    out = []
    for batch, seq in WORKLOAD_SHAPES:
        # SOL-ExecBench rejects a workload that mixes custom and scalar inputs, so the scalars
        # come from ``generate_inputs`` too
        inputs = {n: {"type": "custom"} for n in definition(profile)["inputs"]}
        out.append(
            {
                "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}/B{batch}/S{seq}")),
                "axes": {"B": batch, "S": seq},
                "inputs": inputs,
                "tolerance": {
                    "max_atol": tolerance.atol,
                    "max_rtol": tolerance.rtol,
                    "required_matched_ratio": 1.0,
                },
            }
        )
    return out


def mismatch_problems(value: Any) -> list[str]:
    """Why ``value`` is not a located mismatch (``mismatch.json``). Nothing here runs it."""

    if not isinstance(value, dict):
        return ["a located mismatch is an object"]
    known = {**MISMATCH_REQUIRED, **MISMATCH_OPTIONAL}
    out = [f"{name} is missing" for name in MISMATCH_REQUIRED if name not in value]
    for name, item in value.items():
        if name not in known:
            out.append(f"{name} is not a field")
        elif type(item) not in known[name][0]:
            out.append(f"{name} has type {type(item).__name__}")
        elif type(item) is int and item < 0:
            out.append(f"{name} is negative")
    if out:
        return out
    if value["schema_version"] != MISMATCH_SCHEMA:
        out.append(f"schema_version must be {MISMATCH_SCHEMA}")
    if not value["command"] or not all(isinstance(a, str) for a in value["command"]):
        out.append("command must be a non-empty list of strings")
    if value.get("direction", "forward") not in ("forward", "backward"):
        out.append("direction must be forward or backward")
    return out


def trajectory_context() -> dict[str, Any]:
    """Sidecar that neither public schema has: the invariant and the trajectory gate."""

    return {
        "schema_version": "rlkernel.trajectory_context.v1",
        "track": "BI",
        "definitions": [definition(p)["name"] for p in pb.PROFILES.values()],
        "invariants": {
            "bitwise_across": ["batch_composition", "batch_order", "sequence_split", "token_order"],
            "applies_to": ["q_out", "k_out", "grad_q", "grad_k"],
            "bitwise_repeat": "all outputs",
            "not_compared_across_splits": ["grad_weight_q", "grad_weight_k"],
        },
        "trajectory": {
            "contract": "rlkernel.denoising_trajectory.v1",
            "modes": ["forced", "free_running"],
            "class": "strict",
            "modality": "joint video and audio",
            "tolerance_contract_fingerprint": numerical.tolerance_contract_fingerprint(),
            "heldout": "seeds, requests and references are not part of this package",
        },
        "verification": {
            "operator_correctness": "required",
            "batch_invariance": "required",
            "backward": "required",
            "train_rollout_alignment": "required",
            "full_trajectory_replay": "required",
            "implicit_fallback": "forbidden",
            "operator_tests": "required",
            "regression_case": "required, and it fails on the broken kernel it names",
        },
        "located_mismatch": {
            "file": "mismatch.json, optional: the failure that this task was opened for",
            "schema_version": MISMATCH_SCHEMA,
            "required": {n: meaning for n, (_, meaning) in MISMATCH_REQUIRED.items()},
            "optional": {n: meaning for n, (_, meaning) in MISMATCH_OPTIONAL.items()},
        },
        "evidence": {p.name: p.evidence for p in pb.PROFILES.values()},
    }


def write_task_files(out: Path) -> None:
    def dump(value: Any, **kw: Any) -> str:
        return json.dumps(value, **kw) + "\n"

    for name, profile in pb.PROFILES.items():
        (out / f"definition_{name}.json").write_text(dump(definition(profile), indent=2))
        rows = "".join(dump(w) for w in workloads(profile))
        (out / f"workload_{name}.jsonl").write_text(rows)
    (out / "trajectory_context.json").write_text(dump(trajectory_context(), indent=2))


def write_generator_package(out: Path, mismatch: dict[str, Any] | None = None) -> None:
    """Everything the generator sees. No evaluator code, thresholds file or held-out data.

    ``mismatch`` goes in as it is, so whoever located it keeps held-out seeds out of it.
    """

    if mismatch is not None and (problems := mismatch_problems(mismatch)):
        raise ValueError("; ".join(problems))
    out.mkdir(parents=True)
    if mismatch is not None:
        (out / "mismatch.json").write_text(json.dumps(mismatch, indent=2) + "\n")
    for name in ("SPEC.md", "reference.py"):
        shutil.copy(pb.TASK_DIR / name, out / name)
    write_task_files(out)
    fixtures = out / "visible_fixtures"
    fixtures.mkdir()
    for p_index, profile in enumerate(pb.PROFILES.values()):
        for s_index, (batch, seq) in enumerate(VISIBLE_SHAPES):
            x = pb.make_inputs(profile, batch, seq, seed=1 + 10 * p_index + s_index)
            fwd = {n: x[n] for n in pb.TENSOR_INPUTS[:6]}
            golden = (
                *pb.golden.forward(**fwd, **profile.scalars()),
                *pb.golden.backward(**x, eps=profile.eps),
            )
            names = pb.FORWARD_OUTPUTS + pb.BACKWARD_OUTPUTS
            x.update({f"golden.{n}": t.contiguous() for n, t in zip(names, golden)})
            save_file(x, str(fixtures / f"{profile.name}_b{batch}_s{seq}.safetensors"))


_RUN = '''

def run(q, k, weight_q, weight_k, cos, sin, eps, round_cross, grad_q_out, grad_k_out):
    """SOL-ExecBench entry point: both directions of one call."""
    out = forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross)
    grads = backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps)
    return (*out, *grads)
'''


def solution_json(candidate: Path, profile: pb.Profile) -> dict[str, Any]:
    """A candidate as a SOL-ExecBench Solution. Writing it is local; submitting it is not."""

    manifest = json.loads((candidate / "candidate.json").read_text())
    return {
        "name": f"{manifest['name']}_{profile.name}",
        "definition": definition(profile)["name"],
        "author": manifest["author"],
        "spec": {
            "languages": ["triton"],
            "target_hardware": ["B200"],
            "entry_point": "kernel.py::run",
            "dependencies": ["torch", "triton >= 3.7"],
            "destination_passing_style": False,
        },
        "sources": [{"path": "kernel.py", "content": (candidate / "kernel.py").read_text() + _RUN}],
    }


if __name__ == "__main__":
    write_task_files(pb.TASK_DIR)
