# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the condition inputs of a run with the official pipeline's, offline.

    python -m rl_engine.validation.trajectory.condition_reference \\
        --run rollout.pt --reference official.pt \\
        --expect-difference "vae_latents=the official pipeline samples the posterior" \\
        --max-rel-l2 vision_features.fp32=LIMIT

The replay check compares the rollout with the trainer, so it cannot see a bug they share.
This command can, given a record of the same samples made by the official pipeline.

Each file is a sealed artifact (``.json``) or the output of :func:`save_conditions`, which
also holds the tensors. The fields the online check does not compare (vision features) are
measured here as a relative L2, and need the tensors.

* No threshold lives here. A measured field without ``--max-rel-l2`` leaves the verdict
  ``incomplete``, which is not a pass.
* To tell rounding from a different implementation, run the encoder once more in FP32 on both
  sides (:func:`fp32_weights`) and record the result as a second field, for example
  ``vision_features.fp32``. Rounding shrinks with the precision; an implementation
  difference stays.
* ``--expect-difference FIELD=REASON`` accepts a known, intended difference. It is always
  printed.

Exit code: 0 ``pass``, 1 ``fail``, 3 ``incomplete``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch

from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.contracts.trajectory.comparison import REL_L2_EPS

EXIT_CODES = {"pass": 0, "fail": 1, "incomplete": 3}


@contextlib.contextmanager
def fp32_weights(module: Any) -> Iterator[Any]:
    """Run ``module`` with FP32 weights and without TF32, then put everything back, bit for bit.

    PyTorch lets cuDNN convolutions use TF32 by default, which is far less precise than FP32.
    Autocast and casts written into the module's forward still apply; turn those off too, and
    check that the output is FP32. Weights that were loaded in BF16 keep that rounding, so load
    them in the same dtype on both sides.
    """

    switches = (torch.backends.cudnn, torch.backends.cuda.matmul)
    allowed = [switch.allow_tf32 for switch in switches]
    tensors = [t for t in (*module.parameters(), *module.buffers()) if t.is_floating_point()]
    kept = [(t, t.data) for t in tensors]
    try:
        for switch in switches:
            switch.allow_tf32 = False
        for tensor in tensors:
            tensor.data = tensor.data.float()
        yield module
    finally:
        for switch, value in zip(switches, allowed):
            switch.allow_tf32 = value
        for tensor, data in kept:
            tensor.data = data


def save_conditions(path: str, record: Mapping[str, Any], tensors: Mapping[str, Any]) -> None:
    """Write a record and the tensors its recorder kept, for the command."""

    cond.validate(record)
    torch.save({cond.ARTIFACT_KEY: dict(record), "tensors": dict(tensors)}, path)


def load_conditions(path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(record, tensors)``; tensors that are not the recorded ones are refused."""

    tensors: dict[str, Any] = {}
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            artifact = json.load(f)
        schema.verify(artifact)
        if cond.ARTIFACT_KEY not in artifact:
            raise ValueError(f"{path}: the artifact recorded no condition inputs")
        record = artifact[cond.ARTIFACT_KEY]
    else:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        record, tensors = saved[cond.ARTIFACT_KEY], saved["tensors"]
        cond.validate(record)
    for sample in record["samples"]:
        for name, entry in sample["fields"].items():
            tensor = tensors.get(cond.condition_key(sample["sample_id"], name))
            if tensor is not None and dg.tensor_digest(tensor) != entry["sha256"]:
                raise ValueError(f"{path}: {sample['sample_id']} {name} is not the recorded tensor")
    return record, tensors


def _measure(run: Any, reference: Any) -> dict[str, float] | None:
    if run is None or reference is None or run.shape != reference.shape:
        return None
    a, b = run.double(), reference.double()
    diff = a - b
    if not diff.numel():
        return {"max_abs": 0.0, "rel_l2": 0.0}
    return {
        "max_abs": float(diff.abs().max()),
        "rel_l2": float(diff.norm()) / max(float(b.norm()), REL_L2_EPS),
    }


def compare_with_reference(
    run: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    run_tensors: Mapping[str, Any] | None = None,
    reference_tensors: Mapping[str, Any] | None = None,
    expected_differences: Mapping[str, str] | None = None,
    max_rel_l2: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The command's report. ``verdict`` is ``pass``, ``fail`` or ``incomplete``."""

    run_t, ref_t = run_tensors or {}, reference_tensors or {}
    expected, limits = dict(expected_differences or {}), dict(max_rel_l2 or {})
    base = cond.compare_conditions(run, reference)
    known = {n for r in (run, reference) for s in r["samples"] for n in s["fields"]}
    for name in (*expected, *limits):
        if name not in known and name not in cond.KINDS:
            raise ValueError(f"{name!r} is not a recorded field")

    def measure(sample: str, field: str) -> dict[str, float] | None:
        key = cond.condition_key(sample, field)
        return _measure(run_t.get(key), ref_t.get(key))

    report: dict[str, Any] = {
        "verdict": "pass",
        "compared": base["compared"],
        "mismatches": [],
        "expected_differences": [],
        "measured": [],
        "not_judged": [],
        "absent": base["absent"],
    }
    for found in base["mismatches"]:
        entry = dict(found)
        measured = None
        if found["sample"] is not None and found["field"] is not None:
            measured = measure(found["sample"], found["field"])
        if measured is not None:
            entry.update(measured)
        if found["field"] in expected:
            entry["reason"] = expected[found["field"]]
            report["expected_differences"].append(entry)
        else:
            report["mismatches"].append(entry)
    for found in base["not_compared"]:
        sample, field = found["sample"], found["field"]
        entry = {"sample": sample, "field": field}
        measured = {"max_abs": 0.0, "rel_l2": 0.0} if found["same_bytes"] else None
        measured = measured or measure(sample, field)
        if measured is None:
            report["not_judged"].append({**entry, "why": "no tensors to measure"})
            continue
        entry.update(measured)
        report["measured"].append(entry)
        if field in limits:
            entry["max_rel_l2"] = limits[field]
            if not measured["rel_l2"] <= limits[field]:
                report["mismatches"].append({**entry, "why": "relative L2 above the given limit"})
        elif field in expected:
            entry["reason"] = expected[field]
        elif not found["same_bytes"]:
            report["not_judged"].append({**entry, "why": "no limit given"})
    if report["mismatches"]:
        report["verdict"] = "fail"
    elif report["not_judged"]:
        report["verdict"] = "incomplete"
    return report


def format_report(report: Mapping[str, Any]) -> str:
    def numbers(entry: Mapping[str, Any]) -> str:
        return f" (rel L2 {entry['rel_l2']:.3g})" if "rel_l2" in entry else ""

    lines = [f"verdict: {report['verdict']} ({report['compared']} fields compared byte for byte)"]
    for entry in report["mismatches"]:
        lines.append(f"  mismatch   {cond.describe(entry)}{numbers(entry)}")
    for entry in report["expected_differences"]:
        lines.append(f"  expected   {cond.describe(entry)}{numbers(entry)} -- {entry['reason']}")
    for entry in report["measured"]:
        limit = f", limit {entry['max_rel_l2']:.3g}" if "max_rel_l2" in entry else ""
        lines.append(f"  measured   {entry['sample']} {entry['field']}{numbers(entry)}{limit}")
    for entry in report["not_judged"]:
        lines.append(f"  not judged {entry['sample']} {entry['field']}: {entry['why']}")
    for entry in report["absent"]:
        lines.append(f"  absent     {entry['sample']} {entry['kind']}: {entry['why']}")
    return "\n".join(lines)


def _pairs(values: Sequence[str], parser: argparse.ArgumentParser) -> dict[str, str]:
    out = {}
    for value in values:
        name, sep, text = value.partition("=")
        if not (name and sep and text.strip()):
            parser.error(f"expected FIELD=VALUE, got {value!r}")
        out[name] = text
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--run", required=True, help="record of the rollout or the trainer")
    parser.add_argument("--reference", required=True, help="record of the official pipeline")
    parser.add_argument("--expect-difference", action="append", default=[], metavar="FIELD=REASON")
    parser.add_argument("--max-rel-l2", action="append", default=[], metavar="FIELD=LIMIT")
    parser.add_argument("--json", help="also write the report here")
    args = parser.parse_args(argv)
    limits = {k: float(v) for k, v in _pairs(args.max_rel_l2, parser).items()}
    run, run_tensors = load_conditions(args.run)
    reference, reference_tensors = load_conditions(args.reference)
    report = compare_with_reference(
        run,
        reference,
        run_tensors=run_tensors,
        reference_tensors=reference_tensors,
        expected_differences=_pairs(args.expect_difference, parser),
        max_rel_l2=limits,
    )
    print(format_report(report))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, sort_keys=True)
    return EXIT_CODES[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
