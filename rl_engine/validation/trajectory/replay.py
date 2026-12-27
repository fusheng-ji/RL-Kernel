# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Capture and replay denoising trajectories through a model adapter.

* :func:`capture` runs the adapter from its own initial state and draws and records a
  sealed trajectory (the reference, or a candidate to compare as-captured).
* :func:`replay` re-runs a candidate adapter against a sealed reference with the
  reference's initial state and random draws:

  - ``forced``: every step gets the *reference* state and solver history, so each step's
    error is local and the first failing step is isolated;
  - ``free_running``: the candidate's own outputs feed its next step, so errors propagate
    (they may grow or decay) and the path deviation is measured.

An adapter may also have ``condition_inputs()``, returning the record of
:class:`~rl_engine.contracts.trajectory.condition_inputs.ConditionRecorder`. The record is
sealed with the trajectory, and :func:`replay` raises ``ConditionInputMismatch`` before the
first step when the candidate was not given the reference's conditions.

Adapters own model specifics; this module never touches weights, schedulers or kernels.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from rl_engine.contracts import numerical
from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import condition_inputs as cond
from rl_engine.contracts.trajectory import schema

MODES = ("forced", "free_running")


class DenoisingAdapter(Protocol):
    """What the trajectory driver needs from a model integration."""

    streams: tuple[str, ...]
    boundaries: tuple[str, ...]
    state_boundary: str
    rng_kind: str

    def describe_model(self) -> Mapping[str, Any]:
        """Model / checkpoint / adapter identity (hashes, revisions)."""

    def describe_solver(self) -> Mapping[str, Any]:
        """Scheduler family, step count and guidance settings."""

    def sigma_grids(self) -> Mapping[str, list[float]] | None:
        """Per-stream sigma grid with ``num_steps + 1`` entries, or ``None``."""

    def initial_state(self) -> Mapping[str, Any]:
        """Initial latent per stream."""

    def initial_solver_state(self) -> Mapping[str, Any]:
        """Solver history before step 0 (empty for single-step solvers)."""

    def draw(self, index: int) -> Mapping[str, Any]:
        """Random draws step ``index`` consumes (empty for deterministic samplers)."""

    def step(
        self,
        index: int,
        state: Mapping[str, Any],
        draws: Mapping[str, Any],
        solver_state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Any]]:
        """Return ``(outputs[boundary][stream], next_solver_state)``."""

    def dispatch_witness(self) -> Mapping[str, str]:
        """Which backend / kernel ran the last step (empty if not observable)."""


def build_profile(
    profile_id: str,
    *,
    strict: bool = True,
    dispatch: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A numerical profile bound to the current WS1 tolerance contract."""

    return {
        "profile_id": profile_id,
        "strict": strict,
        "dispatch": None if dispatch is None else dict(sorted(dispatch.items())),
        "tolerance_contract_fingerprint": numerical.tolerance_contract_fingerprint(),
        **dict(extra or {}),
    }


def _condition_inputs(adapter: DenoisingAdapter) -> Mapping[str, Any] | None:
    # Not a Protocol member: existing adapters without it stay valid.
    method = getattr(adapter, "condition_inputs", None)
    return None if method is None else method()


def _recorder(
    adapter: DenoisingAdapter,
    profile: Mapping[str, Any],
    initial: Mapping[str, Any],
    num_steps: int,
    label: str,
    metadata: Mapping[str, Any],
    conditions: Mapping[str, Any] | None,
) -> schema.TrajectoryRecorder:
    return schema.TrajectoryRecorder(
        streams=adapter.streams,
        boundaries=adapter.boundaries,
        state_boundary=adapter.state_boundary,
        initial_state=initial,
        sigma_grids=adapter.sigma_grids(),
        num_steps=num_steps,
        model=adapter.describe_model(),
        solver=adapter.describe_solver(),
        profile=profile,
        rng_kind=adapter.rng_kind,
        label=label,
        metadata=metadata,
        keep_tensors=True,
        condition_inputs=conditions,
    )


def capture(
    adapter: DenoisingAdapter,
    profile: Mapping[str, Any],
    *,
    num_steps: int,
    label: str = "reference",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``num_steps`` steps and return ``(sealed artifact, kept tensors)``."""

    initial = dict(adapter.initial_state())
    conditions = _condition_inputs(adapter)
    rec = _recorder(adapter, profile, initial, num_steps, label, {"mode": "capture"}, conditions)
    state, solver_state = initial, dict(adapter.initial_solver_state())
    for index in range(num_steps):
        draws = dict(adapter.draw(index))
        outputs, next_solver = adapter.step(index, state, draws, solver_state)
        rec.record_step(
            index,
            outputs=outputs,
            draws=draws,
            solver_state=solver_state,
            dispatch=adapter.dispatch_witness(),
        )
        state, solver_state = dict(outputs[adapter.state_boundary]), dict(next_solver)
    return rec.seal(), rec.tensors


def replay(
    adapter: DenoisingAdapter,
    reference: Mapping[str, Any],
    reference_tensors: Mapping[str, Any],
    *,
    mode: str,
    profile: Mapping[str, Any],
    tolerance: Any | None = None,
    label: str = "candidate",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Replay ``adapter`` on the reference's sealed inputs; return (report, artifact, tensors)."""

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    schema.verify(reference)
    conditions = _condition_inputs(adapter)
    expected = reference.get(cond.ARTIFACT_KEY)
    if expected is not None or conditions is not None:
        cond.require_match(expected, conditions)
    steps = reference["num_steps"]
    streams = reference["streams"]
    sb = reference["state_boundary"]

    def ref_state(step: int) -> dict[str, Any]:
        return {s: reference_tensors[schema.tensor_key(step, sb, s)].clone() for s in streams}

    def ref_solver(step: int) -> dict[str, Any]:
        names = reference["step_records"][step]["solver_state"]
        return {n: reference_tensors[schema.solver_key(step, n)].clone() for n in names}

    def ref_draws(step: int) -> dict[str, Any]:
        names = reference["step_records"][step]["draws"]
        return {s: reference_tensors[schema.draw_key(step, s)].clone() for s in names}

    initial = ref_state(schema.INITIAL_STEP)
    rec = _recorder(adapter, profile, initial, steps, label, {"mode": mode}, conditions)
    state, solver_state = initial, ref_solver(0)
    for index in range(steps):
        if mode == "forced" and index > 0:
            state, solver_state = ref_state(index - 1), ref_solver(index)
        draws = ref_draws(index)
        outputs, next_solver = adapter.step(index, state, draws, solver_state)
        rec.record_step(
            index,
            outputs=outputs,
            draws=draws,
            solver_state=solver_state,
            dispatch=adapter.dispatch_witness(),
        )
        state, solver_state = dict(outputs[sb]), dict(next_solver)
    artifact = rec.seal()
    report = cmp.compare(
        reference,
        artifact,
        tolerance=tolerance,
        reference_tensors=reference_tensors,
        candidate_tensors=rec.tensors,
        mode=mode,
    )
    return report, artifact, rec.tensors


__all__ = ["MODES", "DenoisingAdapter", "build_profile", "capture", "replay"]
