# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Step-0 ratio gate on the CPU LoRA flow: exact ratio across batch shapes, every fault named."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.validation.trajectory import policy as pol
from rl_engine.validation.trajectory.ratio_gate import ratio_gate
from rl_engine.validation.trajectory.synthetic_policy import SyntheticLoraPolicy, synthetic_lora

STEPS = 6
WINDOW = pol.SDEWindow(steps=tuple(range(STEPS)))
REQUESTS = [pol.Request(sample_id=i, seed=40 + i) for i in range(3)]
OTHER_SHAPES = [[2], [1, 0]]


def make(**kw) -> SyntheticLoraPolicy:
    policy = SyntheticLoraPolicy(num_steps=STEPS, **kw)
    policy.lora, policy.version = synthetic_lora(5), 1
    return policy


def run(policy, window=WINDOW, requests=REQUESTS):
    return pol.rollout(policy, requests, window, profile_id="cpu")


@pytest.fixture(scope="module")
def records():
    return run(make())


def gate(policy, records, batches=OTHER_SHAPES, **kw):
    return ratio_gate(policy, records, batches, profile_id="cpu", **kw)


def kinds(report) -> set[str]:
    return {c["kind"] for c in report["conditions"]}


# --- the log-prob reference ---------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 7, 1024, 1025, 8193, 3 * 8192 + 5])
def test_reference_row_sums(k):
    x = torch.randn(3, k, generator=torch.Generator().manual_seed(k))
    got = pol.reference_row_sums(x)
    assert torch.allclose(got.double(), x.double().sum(1), atol=1e-6 * float(x.abs().sum()))
    assert torch.equal(got[1:2], pol.reference_row_sums(x[1:2]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [1, 7, 1023, 1024, 1025, 8191, 8193, 3 * 8192 + 5])
def test_reference_row_sums_is_the_kernel_bitwise(k):
    row_mean = pytest.importorskip("rl_engine.backends.shared.triton.reduction.row_mean")
    x = torch.randn(3, k, generator=torch.Generator().manual_seed(k))
    assert dg.tensor_digest(row_mean.row_sums(x.cuda())) == dg.tensor_digest(
        pol.reference_row_sums(x)
    )


# --- records ------------------------------------------------------------------------------


def test_one_sealed_artifact_per_sample_with_policy_metadata(records):
    assert [r.sample_id for r in records] == [0, 1, 2]
    for r in records:
        schema.verify(r.artifact)
        p = r.policy
        assert p["version"] == 1 and p["seed"] == 40 + r.sample_id
        assert p["sde_window"]["steps"] == list(range(STEPS))
        assert p["batch"] == {"size": 3, "row": r.sample_id, "sample_ids": [0, 1, 2]}
        assert len(p["steps"]) == STEPS
        for k, (meta, rec) in enumerate(zip(p["steps"], r.artifact["step_records"])):
            assert meta["mean_sha256"] == rec["digests"]["mean"]
            assert meta["log_prob_sha256"] == rec["digests"]["log_prob"]
            held = r.tensors[schema.tensor_key(k, "log_prob", "video")]
            assert float.fromhex(meta["log_prob"]["video"]) == float(held)
        # the step to sigma 0 adds no noise, so it has no probability of its own
        assert [m["stochastic"] for m in p["steps"]] == [True] * (STEPS - 1) + [False]


def test_a_rollout_does_not_depend_on_its_batch(records):
    alone = run(make(), requests=REQUESTS[1:2])[0]
    assert alone.artifact["final_state_sha256"] == records[1].artifact["final_state_sha256"]
    assert alone.artifact["step_records"] == records[1].artifact["step_records"]


# --- the gate -----------------------------------------------------------------------------


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("batches", [[[0, 1, 2]], [[0], [1], [2]], OTHER_SHAPES])
def test_ratio_is_exactly_one_in_any_batch_shape(records, batches, grad):
    report = gate(make(), records, batches, grad=grad)
    assert report["verdict"] == "pass", report["conditions"]
    assert report["ratio_not_one"] == report["bitwise_differing"] == 0
    assert report["transitions"] == 3 * STEPS * 2
    assert report["transitions_with_noise"] == 3 * (STEPS - 1) * 2
    assert report["first_divergence"] is None


def test_layout_dependent_kernel_is_attributed_to_the_batch_shape():
    records = run(make(fault="layout_dependent"))
    report = gate(make(fault="layout_dependent"), records)
    assert report["verdict"] == "fail"
    assert "batch_shape" in kinds(report)
    assert report["batch_shape_attribution"]["explained_by_batch_shape"] > 0
    # only sample 2 was recomputed alone; the batch of two ran the rollout's kernel
    assert {d["sample_id"] for d in report["differences"]} == {2}
    assert gate(make(fault="layout_dependent"), records, [[0, 1, 2]])["verdict"] == "pass"


@pytest.mark.parametrize("fault", ["perturbed_op", "perturbed_ulp"])
def test_a_perturbed_kernel_fails_at_the_perturbed_step(records, fault):
    report = gate(make(fault=fault, fault_step=3), records)
    assert report["verdict"] == "fail"
    first = report["first_divergence"]
    assert (first["step"], first["boundary"], first["stream"]) == (3, "velocity", "video")
    assert {d["step"] for d in report["differences"]} == {3}  # forced replay: the error is local
    assert "batch_shape" not in kinds(report)
    if fault == "perturbed_op":
        assert "ratio" in kinds(report) and report["ratio_not_one"] > 0


def test_a_ratio_of_one_does_not_hide_a_difference(records):
    report = gate(make(fault="perturbed_ulp", fault_step=3), records)
    hidden = [d for d in report["differences"] if d["ratio_is_one"]]
    assert hidden and "hidden_by_ratio" in kinds(report)


def test_every_violated_condition_is_listed(records):
    """Kernel selection, precision, hidden fallback and a wrong SDE window in one report."""

    class Broken(SyntheticLoraPolicy):
        def declared_dispatch(self):
            return {"matmul": "desc", "precision.velocity": "torch.bfloat16"}

        def velocity(self, index, states, ids):
            out = super().velocity(index, states, ids)
            if index == 4:
                self._ran["matmul"] = "reference_fallback"
                self._ran["precision.velocity"] = "torch.float16"
            return out

    policy = Broken(num_steps=STEPS, kernel="desc")
    policy.lora, policy.version = synthetic_lora(6), 1  # other weights, too
    report = gate(policy, records)
    assert report["verdict"] == "fail"
    assert {"inputs", "kernel_selection", "precision", "hidden_fallback", "ratio"} <= kinds(report)
    fallback = [c for c in report["conditions"] if c["kind"] == "hidden_fallback"]
    assert [c["steps"] for c in fallback] == [[4]] and "reference_fallback" in fallback[0]["detail"]


def test_hidden_fallback_and_precision_faults(records):
    report = gate(make(fault="hidden_fallback"), records)
    assert "hidden_fallback" in kinds(report) and report["first_divergence"]["step"] == 2
    report = gate(make(fault="precision"), records)
    assert "precision" in kinds(report) and report["verdict"] == "fail"


def test_the_stored_next_latent_is_what_is_scored(records):
    """A shifted mean must change the log-prob. Scoring a fresh draw around the new mean would
    give the old log-prob back and hide it."""

    policy = make(fault="perturbed_op", fault_step=1)
    item = pol.score(policy, records, [[0, 1, 2]], profile_id="cpu")[0]
    key = schema.tensor_key(1, "log_prob", "video")
    assert not torch.equal(item.tensors[key], records[0].tensors[key])


def test_edited_records_are_not_judged(records):
    broken = pol.Record(records[0].artifact, dict(records[0].tensors))
    key = schema.tensor_key(2, "log_prob", "video")
    broken.tensors[key] = broken.tensors[key] + 1
    report = gate(make(), [broken, *records[1:]])
    assert kinds(report) == {"artifact"} and report["verdict"] == "fail"
    edited = copy.deepcopy(records[0].artifact)
    edited["metadata"]["policy"]["version"] = 9
    report = gate(make(), [pol.Record(edited, records[0].tensors), *records[1:]])
    assert kinds(report) == {"artifact"}


def test_a_trajectory_without_noise_is_vacuous():
    window = pol.SDEWindow(steps=())
    records = run(make(), window=window)
    report = gate(make(), records)
    assert kinds(report) == {"vacuous"} and report["verdict"] == "fail"


def test_the_window_limits_the_noise():
    window = pol.SDEWindow(steps=(1, 2))
    records = run(make(), window=window)
    assert gate(make(), records)["verdict"] == "pass"
    steps = records[0].policy["steps"]
    assert [m["stochastic"] for m in steps] == [False, True, True, False, False, False]
    assert [bool(r["draws"]) for r in records[0].artifact["step_records"]] == [
        m["stochastic"] for m in steps
    ]
    assert all(float.fromhex(m["log_prob"]["video"]) == 0.0 for m in steps if not m["stochastic"])


def test_micro_batches_must_cover_every_record_once(records):
    for batches in ([[0, 1]], [[0, 1], [1, 2]], [[0, 1, 2, 3]]):
        with pytest.raises(ValueError):
            gate(make(), records, batches)


def test_nan_is_a_violation(records):
    class Nan(SyntheticLoraPolicy):
        def velocity(self, index, states, ids):
            out = dict(super().velocity(index, states, ids))
            if index == 1:
                out["audio"] = out["audio"] * math.nan
            return out

    policy = Nan(num_steps=STEPS)
    policy.lora, policy.version = synthetic_lora(5), 1
    report = gate(policy, records)
    assert "ratio" in kinds(report) and report["first_divergence"]["step"] == 1
