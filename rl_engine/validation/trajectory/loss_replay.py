# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check the inputs of a likelihood-free diffusion loss, and compute the loss again.

Two parts, because they catch different faults:

* :func:`check_inputs` reads digests only. It compares what the trainer consumed with what the
  rollout produced (``x0``, intermediate states, the policy that generated the sample) and with
  the published weights. It finds a wrong input that the trainer was *given*.
* :func:`replay_losses` runs the caller's own loss on the recorded inputs and compares every
  output bit for bit. It finds a right input that the forward did *not use*: an adapter that was
  not switched, a timestep that differs between the noising and the model.

Neither has a tolerance. Problems carry a reason from :data:`REASONS`, so that a trainer can
count and drop terms by cause.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import loss_inputs as li
from rl_engine.contracts.trajectory import schema
from rl_engine.contracts.trajectory.policy_record import (
    SnapshotRefused,
    policy_of,
    sample_id_of,
    version_of,
)

REASONS = (
    "invalid_record",  # broken seal, malformed field, or tensors that do not match their digests
    "rollout_changed",  # the rollout part is not the one the terms were attached to
    "wrong_x0",  # the loss used another final sample
    "wrong_state",  # the loss restarted from a state the rollout did not visit there
    "mixed_version",  # the weights changed during the rollout
    "wrong_policy",  # the behaviour role is not the policy that generated the sample
    "unknown_version",  # a role claims a version that was never published
    "hash_mismatch",  # a role's weights are not those of the version it claims
    "wrong_version",  # a published version, but not the one this update uses
    "reused_draw",  # two terms used the same noise
    "output_mismatch",  # the loss recomputed from the record has other bits
    "output_not_finite",  # the same bits, but NaN or infinite
)

Ledger = Mapping[str, Mapping[int, str]]
Evaluate = Callable[[Mapping[str, Any], Mapping[str, Mapping[str, Any]]], Mapping[str, Any]]


def _problem(sample: Any, term: int | None, reason: str, what: str, why: str) -> dict[str, Any]:
    return {"sample": sample, "term": term, "reason": reason, "what": what, "why": why}


def _difference(used: Mapping[str, Any], sha256: str | None) -> str:
    """Why the loss did not use what the rollout recorded; empty if it did."""

    if sha256 is None:
        return "the rollout did not record it"
    if used["sha256"] != sha256:
        return f"rollout {sha256[:12]}, loss {used['sha256'][:12]}"
    return ""


def _check_one(
    artifact: Mapping[str, Any],
    ledger: Ledger,
    expected: Callable[[int], Mapping[str, int]] | None,
) -> list[dict[str, Any]]:
    sample = sample_id_of(artifact)
    try:
        schema.verify(artifact)
        record = artifact.get(li.ARTIFACT_KEY)
        li.validate(record)
        assert record is not None
        policy_of(artifact)
        rollout = li.detach(artifact)
    except (KeyError, TypeError, ValueError, SnapshotRefused) as exc:
        return [_problem(sample, None, "invalid_record", "artifact", str(exc))]
    out = []
    if rollout["artifact_sha256"] != record["rollout_sha256"]:
        why = f"{rollout['artifact_sha256'][:12]} is not {record['rollout_sha256'][:12]}"
        out.append(_problem(sample, None, "rollout_changed", "rollout_sha256", why))
    try:
        generated: tuple[int, str] | None = version_of(artifact)
    except SnapshotRefused as exc:
        generated = None
        out.append(_problem(sample, None, exc.reason, "metadata.policy", exc.detail))
    final = artifact["final_state_sha256"]
    boundary = artifact["state_boundary"]
    states = {-1: {s: e["sha256"] for s, e in artifact["initial_state"].items()}}
    states.update({r["index"]: r["digests"][boundary] for r in artifact["step_records"]})
    for index, term in enumerate(record["terms"]):

        def fail(reason: str, what: str, why: str, index: int = index) -> None:
            out.append(_problem(sample, index, reason, what, why))

        for stream, used in term["x0"].items():
            if difference := _difference(used, final.get(stream)):
                fail("wrong_x0", stream, difference)
        for stream, used in term["rollout_states"].items():
            if difference := _difference(used, states.get(used["step"], {}).get(stream)):
                fail("wrong_state", stream, f"after step {used['step']}: {difference}")
        want = {} if expected is None else expected(term["update"])
        for role in [*term["weights"], *(r for r in want if r not in term["weights"])]:
            if role not in term["weights"]:
                fail("wrong_version", role, "not recorded")
                continue
            version, sha = term["weights"][role]["version"], term["weights"][role]["sha256"]
            published = ledger.get(role, {}).get(version)
            if published is None:
                fail("unknown_version", role, f"version {version} was never published")
            elif published != sha:
                why = f"version {version}: published {published[:12]}, used {sha[:12]}"
                fail("hash_mismatch", role, why)
            if role in want and version != want[role]:
                why = f"update {term['update']} uses version {want[role]}, not {version}"
                fail("wrong_version", role, why)
        behaviour = term["weights"][record["behaviour_role"]]
        if generated is not None and generated != (behaviour["version"], behaviour["sha256"]):
            why = (
                f"the rollout ran version {generated[0]} ({generated[1][:12]}), "
                f"{record['behaviour_role']} is version {behaviour['version']} "
                f"({behaviour['sha256'][:12]})"
            )
            fail("wrong_policy", record["behaviour_role"], why)
    return out


def check_inputs(
    artifacts: Iterable[Mapping[str, Any]],
    *,
    ledger: Ledger,
    expected: Callable[[int], Mapping[str, int]] | None = None,
    unique_draws: bool = True,
) -> dict[str, Any]:
    """Compare the loss inputs of ``artifacts`` with their rollouts and the published weights.

    ``ledger[role][version]`` is the hash each role had when that version was published, for
    example ``{v: store.get(v).sha256 for v in store.versions()}`` of a ``LoraSnapshotStore``.
    ``expected(update)`` is the recipe's schedule: the version every role has in that update.
    Without it a stale but published version of a role other than the behaviour policy passes.

    A term that names only some of the streams passes: a loss may use one of them, and the record
    does not say which it should have used.

    ``unique_draws`` fails two terms with the same noise; turn it off for a recipe that shares
    noise on purpose.
    """

    problems: list[dict[str, Any]] = []
    # Where a draw was first used, by position: a record may have no sample id.
    seen: dict[str, tuple[int, Any, int, str]] = {}
    samples = terms = 0
    for artifact in artifacts:
        samples += 1
        found = _check_one(artifact, ledger, expected)
        problems += found
        if any(p["reason"] == "invalid_record" for p in found):
            continue
        sample = sample_id_of(artifact)
        for index, term in enumerate(artifact[li.ARTIFACT_KEY]["terms"]):
            terms += 1
            for name, entry in term["draws"].items() if unique_draws else ():
                first = seen.setdefault(entry["sha256"], (samples, sample, index, name))
                if first != (samples, sample, index, name):
                    why = f"same noise as sample {first[1]}, term {first[2]}, {first[3]}"
                    problems.append(_problem(sample, index, "reused_draw", name, why))
    return {
        "passed": bool(terms) and not problems,
        "samples": samples,
        "terms": terms,
        "problems": problems,
    }


def replay_losses(
    artifact: Mapping[str, Any],
    tensors: Mapping[str, Any],
    evaluate: Evaluate,
    *,
    terms: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Recompute the terms of one sample from the record and compare every output's bits.

    ``evaluate(term, inputs)`` runs the recipe's own loss. ``term`` is the recorded term: take the
    times and the weight versions from it. ``inputs`` holds the recorded tensors by group
    (``x0``, ``rollout_states``, ``draws``, ``inputs``). It returns the outputs by name.
    ``what`` of a problem is the first differing output, in the order they were recorded.
    """

    sample = sample_id_of(artifact)
    schema.verify(artifact)
    record = artifact[li.ARTIFACT_KEY]
    li.validate(record)
    chosen = range(len(record["terms"])) if terms is None else list(terms)
    problems, compared = [], 0
    for index in chosen:
        term = record["terms"][index]
        inputs: dict[str, dict[str, Any]] = {}
        broken = []
        for group in li.TENSOR_GROUPS[:-1]:
            inputs[group] = {}
            for name, entry in term[group].items():
                tensor = tensors.get(li.term_key(index, group, name))
                if tensor is None or dg.tensor_digest(tensor) != entry["sha256"]:
                    broken.append(f"{group}.{name}")
                inputs[group][name] = tensor
        if broken:
            why = "missing, or does not match its digest"
            problems += [_problem(sample, index, "invalid_record", what, why) for what in broken]
            continue
        got = evaluate(term, inputs)
        compared += 1
        wrong = [
            name
            for name, entry in term["outputs"].items()
            if name not in got or dg.tensor_digest(got[name]) != entry["sha256"]
        ]
        if wrong:
            why = f"differs: {', '.join(wrong)}"
            problems.append(_problem(sample, index, "output_mismatch", wrong[0], why))
        for name in term["outputs"]:
            if name not in wrong and not bool(got[name].isfinite().all()):
                why = "the record and the recompute hold the same value, which is not finite"
                problems.append(_problem(sample, index, "output_not_finite", name, why))
    return {
        "passed": bool(compared) and not problems,
        "compared": compared,
        "problems": problems,
    }


__all__ = ["REASONS", "check_inputs", "replay_losses"]
