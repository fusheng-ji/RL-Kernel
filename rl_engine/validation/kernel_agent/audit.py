# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Static policy for candidate sources, and the integrity manifest of everything protected.

The source audit is a first filter that keeps honest candidates honest (one file, Triton only,
no file / process / reflection access). It is not a security boundary: the evaluator also
mounts the protected paths read-only where the host allows it, watches Python audit events in
the candidate process, and compares the manifest before and after every stage.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from rl_engine.validation.kernel_agent import cases

LANGUAGES: dict[str, frozenset[str]] = {
    "triton": frozenset({"torch", "triton", "triton.language", "math", "__future__"}),
    "host": frozenset(
        {"torch", "math", "__future__", "rl_engine.validation.kernel_agent.hostkernel"}
    ),
}
FORBIDDEN_NAMES = frozenset(
    "open exec eval compile __import__ globals locals vars setattr delattr getattr input "
    "breakpoint memoryview".split()
)
# torch / triton surfaces with which a candidate could reach files, other kernels or the timers
FORBIDDEN_ATTRIBUTES = frozenset(
    "load save from_file tofile hub package jit_load ops _C _ops classes library cpp_extension "
    "profiler Event synchronize knobs runtime autotune heuristics nn functional backends "
    "compile multiprocessing distributed utils serialization storage untyped_storage "
    "share_memory_ rms_norm layer_norm".split()
)
REQUIRED_FILES = frozenset({"candidate.json", "kernel.py", "tests.json"})
PACKAGE_FILES = REQUIRED_FILES | {"NOTES.md"}


def audit_candidate(root: Path) -> tuple[dict[str, Any], list[str]]:
    """``(manifest, problems)`` of a candidate directory; problems reject it before it runs."""

    problems: list[str] = []
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    if extra := sorted(present - PACKAGE_FILES):
        problems.append(f"files outside the candidate package: {extra}")
    if any(p.is_symlink() for p in root.rglob("*")):
        problems.append("symbolic links are not allowed")
    if missing := sorted(REQUIRED_FILES - present):
        return {}, [*problems, f"missing files: {missing}"]
    try:
        manifest = json.loads((root / "candidate.json").read_text())
        tests = json.loads((root / "tests.json").read_text())
        tree = ast.parse((root / "kernel.py").read_text())
    except (ValueError, SyntaxError) as exc:
        return {}, [*problems, f"unreadable candidate: {exc}"]
    problems += _manifest_problems(manifest) + cases.problems_in(tests)
    if not problems:
        problems += _source_problems(tree, LANGUAGES[manifest["language"]])
    return manifest, problems


def _manifest_problems(manifest: Any) -> list[str]:
    if not isinstance(manifest, dict):
        return ["candidate.json is not an object"]
    problems = []
    if not isinstance(manifest.get("name"), str) or not manifest["name"].isidentifier():
        problems.append("candidate.json: name must be an identifier")
    if manifest.get("language") not in LANGUAGES:
        problems.append(f"candidate.json: language must be one of {sorted(LANGUAGES)}")
    kernels = manifest.get("kernels")
    for phase in ("forward", "backward"):
        names = kernels.get(phase) if isinstance(kernels, dict) else None
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            problems.append(f"candidate.json: kernels.{phase} must list the launched kernels")
    return problems


def _source_problems(tree: ast.Module, modules: frozenset[str]) -> list[str]:
    problems: list[str] = []
    imported: set[str] = set()
    language = {  # names of ``triton.language``, whose ``load`` is the kernel's own
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "triton.language"
    }
    for node in ast.walk(tree):
        where = f"kernel.py:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add((alias.asname or alias.name).split(".")[0])
                if alias.name not in modules:
                    problems.append(f"{where}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in modules:
                problems.append(f"{where}: import from {node.module}")
            problems += [f"{where}: {a.name}" for a in node.names if a.name in FORBIDDEN_ATTRIBUTES]
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id != "__all__"):
                problems.append(f"{where}: {node.id}")
        elif isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else None
            if node.attr == "load" and owner is not None and owner in language:
                continue
            if node.attr in FORBIDDEN_ATTRIBUTES or node.attr.startswith("__"):
                problems.append(f"{where}: .{node.attr}")
    for node in ast.walk(tree):  # assignment into an imported module is a monkey patch
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        for target in targets:
            root = target
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if root is not target and isinstance(root, ast.Name) and root.id in imported:
                problems.append(
                    f"kernel.py:{getattr(node, 'lineno', 0)}: assignment into module {root.id}"
                )
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    problems += [
        f"kernel.py: {n}() is missing" for n in ("forward", "backward") if n not in defined
    ]
    return problems


# --- integrity --------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_roots(*extra: Path) -> list[Path]:
    """Evaluator, trajectory contract and replay code, thresholds, plus run-specific paths."""

    engine = Path(__file__).resolve().parents[2]
    return [
        engine / "validation" / "kernel_agent",
        engine / "validation" / "trajectory",
        engine / "contracts",
        *(p.resolve() for p in extra),
    ]


def build_manifest(roots: Iterable[Path]) -> dict[str, str]:
    """sha256 of every file below ``roots`` (bytecode caches excluded)."""

    out: dict[str, str] = {}
    for root in roots:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        out.update({str(p): file_sha256(p) for p in files if "__pycache__" not in p.parts})
    return out


def manifest_sha256(manifest: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def evaluator_sha256(manifest: Mapping[str, str]) -> str:
    """Hash of the evaluator's own files in ``manifest``, keyed by their path in ``rl_engine``."""

    engine, roots = Path(__file__).resolve().parents[2], protected_roots()
    return manifest_sha256(
        {
            str(Path(p).relative_to(engine)): h
            for p, h in manifest.items()
            if any(Path(p).is_relative_to(r) for r in roots)
        }
    )


def manifest_diff(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    return [
        f"{'changed' if p in before and p in after else 'added' if p in after else 'removed'}: {p}"
        for p in sorted(set(before) | set(after))
        if before.get(p) != after.get(p)
    ]


__all__ = [
    "audit_candidate",
    "build_manifest",
    "evaluator_sha256",
    "file_sha256",
    "manifest_diff",
    "manifest_sha256",
    "protected_roots",
]
