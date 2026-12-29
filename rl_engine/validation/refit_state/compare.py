# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare an updated engine with one that started with the same weights."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from rl_engine.validation.refit_state.schema import (
    RefitFinding,
    RefitFindingKind,
    RefitStateReport,
    StateSnapshot,
)

_WHAT = {
    RefitFindingKind.OUTPUT_CHANGED: "output(s) differ from the engine started with these weights",
    RefitFindingKind.TENSOR_CHANGED: "tensor(s) differ from the engine started with these weights",
    RefitFindingKind.TENSOR_MISSING: "tensor(s) of the started engine do not exist here",
    RefitFindingKind.TENSOR_LEFTOVER: "tensor(s) do not exist in the started engine",
    RefitFindingKind.TENSOR_WITHOUT_DATA: "tensor(s) hold no data in either engine",
    RefitFindingKind.FLAG_CHANGED: "flag(s) differ from the engine started with these weights",
}
# These explain a changed output. While every output is equal they are notes.
_EXPLAINS = (
    RefitFindingKind.TENSOR_LEFTOVER,
    RefitFindingKind.TENSOR_WITHOUT_DATA,
    RefitFindingKind.FLAG_CHANGED,
)
_GROUP = {RefitFindingKind.OUTPUT_CHANGED: "outputs", RefitFindingKind.FLAG_CHANGED: "flags"}
_SHOWN = 3


def _by_source(snapshots: Iterable[StateSnapshot], label: str) -> dict[str, StateSnapshot]:
    out: dict[str, StateSnapshot] = {}
    for snapshot in snapshots:
        if snapshot.source in out:
            raise ValueError(f"{label} has two snapshots of {snapshot.source!r}")
        out[snapshot.source] = snapshot
    if not any(s.tensors for s in out.values()):
        raise ValueError(f"{label} has no tensors: nothing was recorded")
    return out


def _finding(
    kind: RefitFindingKind,
    source: str,
    names: list[str],
    mine: Mapping[str, Any],
    theirs: Mapping[str, Any],
    before: Optional[Mapping[str, Any]],
) -> RefitFinding:
    stale = [n for n in names if before is not None and n in mine and mine[n] == before.get(n)]
    some = names[:_SHOWN]
    if kind is RefitFindingKind.FLAG_CHANGED:
        some = [f"{n} is {mine.get(n, 'absent')}, not {theirs.get(n, 'absent')}" for n in some]
    shown = ", ".join(some) + (", ..." if len(names) > _SHOWN else "")
    kept = f"; {len(stale)} kept the value from before the update" if stale else ""
    message = f"{source}: {len(names)} {_WHAT[kind]}{kept}: {shown}"
    return RefitFinding(kind, source, tuple(names), tuple(stale), message)


def compare_states(
    updated: Iterable[StateSnapshot],
    reference: Iterable[StateSnapshot],
    *,
    before: Iterable[StateSnapshot] = (),
) -> RefitStateReport:
    """Compare ``updated`` with ``reference``, process by process and bit for bit.

    ``reference`` is an engine that started with the new weights and ran the same probe.
    ``before`` is the updated engine before its update; with it the report tells which tensors kept
    their old value.

    A tensor that only the updated engine has, such as an unloaded LoRA slot, a tensor on the meta
    device in both engines and a flag that differs are notes as long as every output is equal.
    Otherwise, or if no output was compared, they are findings.
    """

    new, ref = _by_source(updated, "updated"), _by_source(reference, "reference")
    old = {s.source: s for s in before}
    findings: list[RefitFinding] = []
    explains: list[RefitFinding] = []
    for source in sorted(new.keys() ^ ref.keys()):
        side = "updated" if source in ref else "reference"
        message = f"{source}: no snapshot from the {side} engine"
        findings.append(
            RefitFinding(RefitFindingKind.SOURCE_MISSING, source, (source,), (), message)
        )

    common = sorted(new.keys() & ref.keys())
    tensors = nbytes = outputs = flags = 0
    output_differs = False
    for source in common:
        mine, theirs = new[source], ref[source]
        past = old.get(source)
        shared = [n for n in theirs.tensors if n in mine.tensors]
        # On the meta device: equal records, but no byte was compared.
        empty = [n for n in shared if theirs.tensors[n].on_meta and mine.tensors[n].on_meta]
        names = {
            RefitFindingKind.OUTPUT_CHANGED: [
                n
                for n in sorted(mine.outputs.keys() | theirs.outputs.keys())
                if mine.outputs.get(n) != theirs.outputs.get(n)
            ],
            RefitFindingKind.TENSOR_CHANGED: [
                n for n, r in theirs.tensors.items() if n in mine.tensors and mine.tensors[n] != r
            ],
            RefitFindingKind.TENSOR_MISSING: [n for n in theirs.tensors if n not in mine.tensors],
            RefitFindingKind.TENSOR_LEFTOVER: [n for n in mine.tensors if n not in theirs.tensors],
            RefitFindingKind.TENSOR_WITHOUT_DATA: empty,
            RefitFindingKind.FLAG_CHANGED: [
                n
                for n in sorted(mine.flags.keys() | theirs.flags.keys())
                if mine.flags.get(n) != theirs.flags.get(n)
            ],
        }
        for kind, found in names.items():
            if not found:
                continue
            output_differs |= kind is RefitFindingKind.OUTPUT_CHANGED
            group = _GROUP.get(kind, "tensors")
            before_update = None if past is None else getattr(past, group)
            finding = _finding(
                kind, source, found, getattr(mine, group), getattr(theirs, group), before_update
            )
            (explains if kind in _EXPLAINS else findings).append(finding)
        tensors += len(shared) - len(empty)
        nbytes += sum(theirs.tensors[n].nbytes for n in shared)
        outputs += len(mine.outputs.keys() & theirs.outputs.keys())
        flags += len(mine.flags.keys() & theirs.flags.keys())

    harmless = outputs > 0 and not output_differs
    uncovered = [s.uncovered_bytes for s in new.values() if s.uncovered_bytes is not None]
    return RefitStateReport(
        findings=tuple(findings if harmless else findings + explains),
        notes=tuple(explains if harmless else ()),
        sources=tuple(common),
        tensors_compared=tensors,
        bytes_compared=nbytes,
        outputs_compared=outputs,
        flags_compared=flags,
        uncovered_bytes=max(uncovered, default=None),
    )


__all__ = ["compare_states"]
