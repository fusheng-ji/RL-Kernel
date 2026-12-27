# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""What each sample was conditioned on: the rollout and the replay must have used the same.

The record is the optional top-level field ``condition_inputs`` of
``rlkernel.denoising_trajectory.v1``, one entry per sample, in batch order::

    {"digest_convention": "rlkernel.tensor.dtype_shape_bytes.v1",
     "samples": [
         {"sample_id": "p7-0",
          "fields": {
              "vae_pixels": {"kind": "pixels", "sha256": ..., "shape": ..., "dtype": ...},
              "vae_latents": {"kind": "vae_latents", "posterior": "mean", "sha256": ..., ...},
              "vision_features": {"kind": "vision_features", "sha256": ..., ...}},
          "absent": {"text_features": "no text encoder; the token ids are recorded"}}]}

Every kind in :data:`KINDS` is either recorded or named in ``absent`` with a reason. A kind
that is neither fails the check: a forgotten field, or an encoder that never ran, must not
look like a match.

Fields are compared byte for byte, except the kinds in :data:`RECORDED_ONLY`. Those are
encoder outputs whose bytes differ between two correct kernels, so a digest cannot separate
rounding from a bug. They must still be present with the same shape, and the report names
them under ``not_compared``. ``rl_engine.validation.trajectory.condition_reference`` measures
them offline.

Record a tensor where the model consumes it, in one layout on both sides. Two integrations
that flatten a patch in different orders record different bytes for the same input.

The seal covers the field, so an artifact without it keeps its bytes and its hash.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from rl_engine.contracts.trajectory import digest as dg

ARTIFACT_KEY = "condition_inputs"
KINDS = (
    "pixels",  # resized and normalised, as an encoder receives them
    "vae_latents",  # reference latents; the entry says whether they are the mean or a sample
    "vision_features",
    "text_tokens",
    "text_features",
    "mask",  # attention or frame mask, or the sequence lengths that stand in for one
    "position_ids",
)
POSTERIORS = ("mean", "sampled")
RECORDED_ONLY = {
    "vision_features": "vision encoders round differently across kernels; compare them offline",
}


def condition_key(sample_id: str, name: str) -> str:
    """Key of a kept condition tensor: ``condition.sample.field``."""

    return f"condition.{sample_id}.{name}"


class ConditionRecorder:
    """Collects the conditions of one batch; :meth:`record` returns the plain dict to seal.

    ``absent`` maps the kinds this *model* never has to the reason. It describes the model,
    not one run: do not derive it from what was recorded.
    """

    def __init__(
        self, *, absent: Mapping[str, str] | None = None, keep_tensors: bool = False
    ) -> None:
        self.absent = dict(absent or {})
        self.keep_tensors = keep_tensors
        self.tensors: dict[str, Any] = {}
        self._samples: dict[str, dict[str, dict[str, Any]]] = {}

    def add_sample(self, sample_id: str) -> None:
        """Declare a sample. Batch order is the order of the first mention."""

        self._samples.setdefault(sample_id, {})

    def add(
        self,
        sample_id: str,
        name: str,
        tensor: Any,
        *,
        kind: str,
        posterior: str | None = None,
    ) -> None:
        """Record one tensor of one sample (no batch dimension shared with other samples)."""

        self.add_sample(sample_id)
        fields = self._samples[sample_id]
        if name in fields:
            raise ValueError(f"{sample_id}: {name} is already recorded")
        entry: dict[str, Any] = {
            "kind": kind,
            "sha256": dg.tensor_digest(tensor),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
        if posterior is not None:
            entry["posterior"] = posterior
        _validate_field(sample_id, name, entry)
        fields[name] = entry
        if self.keep_tensors:
            self.tensors[condition_key(sample_id, name)] = tensor.detach().cpu().clone()

    def record(self) -> dict[str, Any]:
        out = {
            "digest_convention": dg.CANONICAL,
            "samples": [
                {
                    "sample_id": sample_id,
                    "fields": {name: dict(entry) for name, entry in sorted(fields.items())},
                    "absent": dict(sorted(self.absent.items())),
                }
                for sample_id, fields in self._samples.items()
            ],
        }
        validate(out)
        return out


def _validate_field(sample_id: str, name: Any, entry: Any) -> None:
    where = f"{sample_id}.{name}"
    if not isinstance(name, str) or not name:
        raise ValueError(f"{sample_id}: a condition field needs a name")
    if not isinstance(entry, Mapping) or not {"kind", "sha256", "shape", "dtype"} <= set(entry):
        raise ValueError(f"{where}: a condition field needs kind, sha256, shape and dtype")
    if entry["kind"] not in KINDS:
        raise ValueError(f"{where}: kind must be one of {KINDS}")
    if entry["kind"] == "vae_latents":
        if entry.get("posterior") not in POSTERIORS:
            raise ValueError(f"{where}: VAE latents must say which posterior: {POSTERIORS}")
    elif "posterior" in entry:
        raise ValueError(f"{where}: only VAE latents have a posterior")


def validate(record: Any) -> None:
    """Raise ``ValueError`` unless ``record`` is well formed.

    A kind that is neither recorded nor explained is well formed (a rollout must be able to
    report it); :func:`compare_conditions` fails it.
    """

    if not isinstance(record, Mapping) or set(record) != {"digest_convention", "samples"}:
        raise ValueError("condition inputs have exactly the keys digest_convention and samples")
    if record["digest_convention"] != dg.CANONICAL:
        raise ValueError(f"condition inputs use the {dg.CANONICAL} digest")
    samples = record["samples"]
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("condition inputs need at least one sample")
    seen = set()
    for sample in samples:
        if not isinstance(sample, Mapping) or set(sample) != {"sample_id", "fields", "absent"}:
            raise ValueError("a condition sample has exactly the keys sample_id, fields, absent")
        sample_id = sample["sample_id"]
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"sample ids must be unique non-empty strings, got {sample_id!r}")
        seen.add(sample_id)
        if not isinstance(sample["fields"], Mapping) or not isinstance(sample["absent"], Mapping):
            raise ValueError(f"{sample_id}: fields and absent are mappings")
        for name, entry in sample["fields"].items():
            _validate_field(sample_id, name, entry)
        recorded = {entry["kind"] for entry in sample["fields"].values()}
        for kind, reason in sample["absent"].items():
            if kind not in KINDS:
                raise ValueError(f"{sample_id}: absent kind must be one of {KINDS}")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{sample_id}: absent {kind} needs a reason")
            if kind in recorded:
                raise ValueError(f"{sample_id}: {kind} is both recorded and declared absent")


def _differences(rollout: Mapping[str, Any], replay: Mapping[str, Any]) -> list[str]:
    """Why two entries of one field are not the same input."""

    why = []
    for key in ("kind", "posterior", "shape"):
        if rollout.get(key) != replay.get(key):
            why.append(f"{key} differs: rollout {rollout.get(key)}, replay {replay.get(key)}")
    if rollout["kind"] in RECORDED_ONLY:
        return why
    if rollout["dtype"] != replay["dtype"]:
        why.append(f"dtype differs: rollout {rollout['dtype']}, replay {replay['dtype']}")
    if not why and rollout["sha256"] != replay["sha256"]:
        why.append("content differs")
    return why


def compare_conditions(
    rollout: Mapping[str, Any] | None, replay: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Compare two records. ``status`` is ``match``, ``mismatch`` or ``not_recorded``.

    ``mismatches`` names the sample, the field and why; ``field`` is ``None`` when the sample
    itself is missing or out of order. ``same_as`` names another sample of the same rollout
    record that holds the replay's value, which is what a swapped or badly grouped batch looks
    like.
    """

    report: dict[str, Any] = {
        "status": "not_recorded",
        "compared": 0,
        "mismatches": [],
        "not_compared": [],
        "absent": [],
    }
    if rollout is None and replay is None:
        return report
    report["status"] = "mismatch"
    mismatches = report["mismatches"]

    def fail(sample: str | None, field: str | None, why: str, **extra: Any) -> None:
        mismatches.append({"sample": sample, "field": field, "why": why, **extra})

    if rollout is None or replay is None:
        side = "rollout" if rollout is None else "replay"
        fail(None, None, f"the {side} recorded no condition inputs")
        return report
    validate(rollout)
    validate(replay)
    left = {s["sample_id"]: s for s in rollout["samples"]}
    right = {s["sample_id"]: s for s in replay["samples"]}
    for sample_id in [*left, *(s for s in right if s not in left)]:
        if sample_id not in right:
            fail(sample_id, None, "sample missing in the replay")
        elif sample_id not in left:
            fail(sample_id, None, "sample missing in the rollout")
    if set(left) == set(right) and list(left) != list(right):
        fail(None, None, f"sample order differs: rollout {list(left)}, replay {list(right)}")

    for sample_id in left:
        if sample_id not in right:
            continue
        a, b = left[sample_id]["fields"], right[sample_id]["fields"]
        for name in [*a, *(n for n in b if n not in a)]:
            if name not in a or name not in b:
                side = "rollout" if name not in a else "replay"
                kind = (a.get(name) or b[name])["kind"]
                reason = (left if name not in a else right)[sample_id]["absent"].get(kind)
                fail(sample_id, name, f"missing in the {side}" + (f" ({reason})" if reason else ""))
                continue
            why = _differences(a[name], b[name])
            kind = a[name]["kind"]
            if kind not in RECORDED_ONLY:
                report["compared"] += 1
            else:
                report["not_compared"].append(
                    {
                        "sample": sample_id,
                        "field": name,
                        "why": RECORDED_ONLY[kind],
                        "same_bytes": a[name]["sha256"] == b[name]["sha256"],
                    }
                )
            if why:
                same_as = next(
                    (
                        other
                        for other, s in left.items()
                        if other != sample_id
                        and s["fields"].get(name, {}).get("sha256") == b[name]["sha256"]
                    ),
                    None,
                )
                extra = {} if same_as is None else {"same_as": same_as}
                fail(sample_id, name, "; ".join(why), **extra)
        recorded = {entry["kind"] for entry in (*a.values(), *b.values())}
        for side, samples in (("rollout", left), ("replay", right)):
            for kind in KINDS:  # a kind that one side recorded is already reported by field
                if kind not in recorded and kind not in samples[sample_id]["absent"]:
                    fail(sample_id, kind, f"not recorded by the {side}, and no reason given")
        for kind, reason in left[sample_id]["absent"].items():
            if kind in right[sample_id]["absent"]:
                report["absent"].append({"sample": sample_id, "kind": kind, "why": reason})
    if not mismatches:
        report["status"] = "match"
    return report


def describe(mismatch: Mapping[str, Any]) -> str:
    """One line for one entry of ``mismatches``."""

    where = " ".join(str(v) for v in (mismatch["sample"], mismatch["field"]) if v is not None)
    same_as = (
        f"; it holds the value of sample {mismatch['same_as']}" if "same_as" in mismatch else ""
    )
    return (f"{where}: " if where else "") + mismatch["why"] + same_as


class ConditionInputMismatch(ValueError):
    """The replay was not given the rollout's conditions; ``report`` has every mismatch."""

    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = dict(report)
        self.mismatches = list(report["mismatches"])
        lines = [describe(m) for m in self.mismatches] or ["neither side recorded any"]
        more = f" (and {len(lines) - 5} more)" if len(lines) > 5 else ""
        super().__init__("condition inputs do not match: " + " | ".join(lines[:5]) + more)


def require_match(
    rollout: Mapping[str, Any] | None, replay: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Call before the first replayed step; raises :class:`ConditionInputMismatch`.

    A missing record raises too: nothing was verified.
    """

    report = compare_conditions(rollout, replay)
    if report["status"] != "match":
        raise ConditionInputMismatch(report)
    return report


def select_samples(
    records: Iterable[Mapping[str, Any]], sample_ids: Sequence[str]
) -> dict[str, Any]:
    """The rollout's record of exactly ``sample_ids``, in this order, out of any number of records.

    A training micro-batch rarely holds the samples of one rollout request batch. Pass the
    records of every rank: a sample that several ranks recorded must be the same on all of
    them, or :class:`ConditionInputMismatch` is raised. A sample nobody recorded raises
    ``KeyError``.
    """

    found: dict[str, dict[str, Any]] = {}
    for record in records:
        validate(record)
        for sample in record["samples"]:
            one = {"digest_convention": dg.CANONICAL, "samples": [sample]}
            first = found.setdefault(sample["sample_id"], one)
            if first is not one:
                require_match(first, one)
    samples = [found[sample_id]["samples"][0] for sample_id in sample_ids]
    selected = {"digest_convention": dg.CANONICAL, "samples": samples}
    validate(selected)
    return selected


__all__ = [
    "ARTIFACT_KEY",
    "KINDS",
    "POSTERIORS",
    "RECORDED_ONLY",
    "ConditionInputMismatch",
    "ConditionRecorder",
    "compare_conditions",
    "condition_key",
    "describe",
    "require_match",
    "select_samples",
    "validate",
]
