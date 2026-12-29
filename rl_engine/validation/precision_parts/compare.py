# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the parts two forwards received."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import torch

from rl_engine.validation.precision_parts.record import Part, PartRecord

# Same formula, other device or order of operations: a few FP32 roundings apart.
CLOSE = 1e-6
_LOW = (torch.bfloat16, torch.float16)
_TEXT = {
    "rounded": "rounded to ",
    "more_precise": "the reference has it rounded to ",
    "dtype": "same values, other dtype",
    "values": "other values",
    "shape": "other shape",
}


@dataclass(frozen=True)
class PartDifference:
    """A part that is not what the reference has. Parts of repeated blocks are one entry."""

    part: str  # numbers in the name replaced by "*"
    kind: str
    # "rounded": the reference's values, rounded to rounded_to
    # "more_precise": the reference has these values rounded
    # "dtype": the same values in another dtype, so arithmetic with them rounds differently
    # "values": other values; "shape": another shape
    problem: str
    reference_dtype: str
    dtype: str
    rounded_to: Optional[str]
    max_abs: Optional[float]
    changed_share: Optional[float]
    first: str
    places: int
    order: int


@dataclass(frozen=True)
class PartReport:
    """Differences in the order of the forward: the first one is where to start looking."""

    differences: tuple[PartDifference, ...]
    compared: int
    not_found: tuple[str, ...]  # parts of the reference that the run does not have

    @property
    def same(self) -> bool:
        """There was something to compare, every part was found, and none differs."""

        return self.compared > 0 and not self.differences and not self.not_found

    def format(self) -> str:
        """The fixed parts one by one, then the weights in one line per problem."""

        lines = [
            f"{len(self.differences)} differences; {self.compared} parts compared, "
            f"{len(self.not_found)} not found"
        ]
        weights: dict[tuple, list[PartDifference]] = {}
        for d in self.differences:
            what = f"{_TEXT[d.problem]}{d.rounded_to or ''}"
            dtypes = f"{d.reference_dtype} in the reference, {d.dtype} here"
            if d.kind == "parameter":
                weights.setdefault((what, dtypes), []).append(d)
                continue
            size = "" if not d.max_abs else f", largest difference {d.max_abs:.3g}"
            share = "" if not d.changed_share else f" in {d.changed_share:.0%} of the elements"
            places = "" if d.places == 1 else f" ({d.places} places, first {d.first})"
            lines.append(f"  {d.kind} {d.part}: {what}{size}{share}; {dtypes}{places}")
        for (what, dtypes), items in weights.items():
            names = ", ".join(d.part for d in items[:4]) + (", ..." if len(items) > 4 else "")
            count = sum(d.places for d in items)
            lines.append(f"  {count} weights: {what}; {dtypes}: {names}")
        return "\n".join(lines)


def _wide(tensor: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(tensor).double() if tensor.is_complex() else tensor.double()


def _name(dtype: Optional[torch.dtype]) -> Optional[str]:
    return None if dtype is None else str(dtype).removeprefix("torch.")


def _rounding(fine: torch.Tensor, coarse: torch.Tensor) -> Optional[torch.dtype]:
    """The dtype that turns ``fine`` into ``coarse``."""

    for dtype in _LOW:
        for start in (fine, fine.float()):  # directly, or through FP32
            if torch.equal(start.to(dtype).double(), coarse):
                return dtype
    return None


def _compare(reference: Part, run: Part) -> Optional[dict]:
    if reference.shape != run.shape:
        return {"problem": "shape"}
    a, b = _wide(reference.values), _wide(run.values)
    if torch.equal(a, b):
        return None if reference.dtype == run.dtype else {"problem": "dtype"}
    diff = torch.where(a == b, 0.0, (a - b).abs())  # inf - inf is not a number
    out = {"max_abs": float(diff.max()), "changed_share": float((diff > 0).double().mean())}
    # An integer dtype truncates; its values can still equal a BF16 or FP16 rounding.
    if reference.dtype.is_floating_point == run.dtype.is_floating_point:
        if (to := _rounding(a, b)) is not None:
            return {**out, "problem": "rounded", "rounded_to": to}
        if (to := _rounding(b, a)) is not None:
            return {**out, "problem": "more_precise", "rounded_to": to}
    # The scale is the largest finite value: a mask of -inf would accept any difference.
    finite = a[a.isfinite()].abs()
    if finite.numel() and out["max_abs"] <= CLOSE * float(finite.max()):
        return None if reference.dtype == run.dtype else {"problem": "dtype"}
    return {**out, "problem": "values"}


def compare_parts(reference: PartRecord, run: PartRecord) -> PartReport:
    """Compare ``run`` with ``reference``. The rule is "as in the reference", not "in FP32"."""

    groups: dict[tuple, list[tuple[Part, Part, dict]]] = {}
    compared, missing = 0, []
    for key, expected in reference.parts.items():
        part = run.parts.get(key)
        if part is None:
            missing.append(key)
            continue
        compared += 1
        found = _compare(expected, part)
        if found is not None:
            name = re.sub(r"(?<=\.)\d+(?=\.)", "*", key)
            group = (name, found["problem"], found.get("rounded_to"), expected.dtype, part.dtype)
            groups.setdefault(group, []).append((expected, part, found))
    differences = []
    for (name, problem, rounded_to, before, after), items in groups.items():
        sizes = [f["max_abs"] for *_, f in items if "max_abs" in f]
        shares = [f["changed_share"] for *_, f in items if "changed_share" in f]
        differences.append(
            PartDifference(
                part=name,
                kind=items[0][0].kind,
                problem=problem,
                reference_dtype=str(_name(before)),
                dtype=str(_name(after)),
                rounded_to=_name(rounded_to),
                max_abs=max(sizes, default=None),
                changed_share=max(shares, default=None),
                first=items[0][0].key,
                places=len(items),
                order=items[0][0].order,
            )
        )
    return PartReport(tuple(sorted(differences, key=lambda d: d.order)), compared, tuple(missing))


@dataclass(frozen=True)
class TableMatch:
    """Where the values of one fixed part come from. ``found`` is one of

    "exact": every value also occurs in a fixed part of the reference;
    "rounded": every value occurs there after rounding to ``rounded_to``;
    "other": neither.
    """

    part: str
    dtype: str
    shape: tuple[int, ...]
    found: str
    rounded_to: Optional[str]


def match_tables(reference: PartRecord, run: PartRecord) -> tuple[TableMatch, ...]:
    """For an implementation with other module names and layouts: look the values up instead.

    Record both with their own ``content``. The lookup ignores positions, so "exact" does not
    prove that a table is used the same way, and "rounded" says only that the table has no more
    precision than ``rounded_to`` and stays within the reference's values.
    """

    def tables(record: PartRecord) -> list[Part]:
        return [
            p
            for p in record.parts.values()
            if p.kind != "parameter" and (p.dtype.is_floating_point or p.dtype.is_complex)
        ]

    pool = torch.cat([_wide(p.values).reshape(-1) for p in tables(reference)]).unique()
    out = []
    for part in tables(run):
        values = _wide(part.values).reshape(-1).unique()
        found, to = "other", None
        if torch.isin(values, pool).all():
            found = "exact"
        else:
            for dtype in _LOW:
                if torch.isin(values, pool.float().to(dtype).double()).all():
                    found, to = "rounded", dtype
                    break
        out.append(TableMatch(part.key, str(_name(part.dtype)), part.shape, found, _name(to)))
    return tuple(out)
