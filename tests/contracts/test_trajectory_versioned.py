# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned trajectories: snapshot window, recompute at an older version, refusals."""

from __future__ import annotations

import copy

import pytest
import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.contracts.trajectory.policy_record import SnapshotRefused, snapshot_sha256
from rl_engine.validation.trajectory import policy as pol
from rl_engine.validation.trajectory import staleness as st
from rl_engine.validation.trajectory import versioned as ver
from tests.contracts.synthetic_policy import NOISE_LEVEL, SyntheticLoraPolicy, synthetic_lora

STEPS = 6
WINDOW = pol.SDEWindow((1, 2, 3), NOISE_LEVEL)


def requests(first: int, n: int = 2):
    return [pol.Request(sample_id=first + i, seed=7) for i in range(n)]


def new_store(policy, max_staleness=2):
    return ver.LoraSnapshotStore(dg.json_sha256(policy.base_model()), max_staleness=max_staleness)


def publish(store, version):
    return store.publish(version, synthetic_lora(version), 0.5)


@pytest.fixture
def engine():
    policy = SyntheticLoraPolicy(num_steps=STEPS)
    store = new_store(policy)
    eng = ver.VersionedEngine(policy, store)
    publish(store, 1)
    eng.sync(1)
    return eng


def generate(engine, first=0, n=2, **kw):
    return engine.generate(requests(first, n), WINDOW, profile_id="cpu", **kw)


def recompute(engine, records, **kw):
    return ver.recompute(engine.policy, records, engine.store, profile_id="cpu", **kw)


def advance(engine, *versions):
    for v in versions:
        publish(engine.store, v)
        engine.sync(v)


def edit(record, **policy_fields):
    """A re-sealed forgery: the seal is valid, the content is not what happened."""

    artifact = copy.deepcopy(record.artifact)
    for step in artifact["metadata"]["policy"]["steps"]:
        step.update({k: v for k, v in policy_fields.items() if k in ("version", "weights_sha256")})
    artifact["metadata"]["policy"].update(policy_fields)
    return pol.Record(schema.seal_dict(artifact), record.tensors)


# --- store --------------------------------------------------------------------------------


def test_store_window_and_refusals(engine):
    store = engine.store
    for v in (2, 3, 4):
        publish(store, v)
    assert store.versions() == [2, 3, 4] and store.latest == 4
    with pytest.raises(SnapshotRefused) as stale:
        store.get(1)
    assert stale.value.reason == "stale"
    with pytest.raises(SnapshotRefused) as unknown:
        store.get(9)
    assert unknown.value.reason == "unknown_version"
    with pytest.raises(SnapshotRefused) as wrong:
        store.get(3, store.get(2).sha256)
    assert wrong.value.reason == "hash_mismatch"
    with pytest.raises(ValueError):
        publish(store, 4)


def test_published_weights_are_copies(engine):
    tensors = synthetic_lora(2)
    snapshot = engine.store.publish(2, tensors, 0.5)
    tensors["video.A"].add_(1)
    assert engine.store.get(2, snapshot.sha256) is snapshot


def test_the_hash_covers_names_bytes_and_scale():
    t = synthetic_lora(1)
    sha = snapshot_sha256(t, 0.5)
    assert sha != snapshot_sha256(t, 0.25)
    assert sha != snapshot_sha256({**t, "video.A": -t["video.A"]}, 0.5)
    renamed = {("x" + k if k == "video.A" else k): v for k, v in t.items()}
    assert sha != snapshot_sha256(renamed, 0.5)


def test_save_and_load(engine, tmp_path):
    publish(engine.store, 2)
    engine.store.save(tmp_path / "store")
    loaded = ver.LoraSnapshotStore.load(tmp_path / "store")
    assert loaded.versions() == [1, 2] and loaded.max_staleness == 2
    assert loaded.get(1).sha256 == engine.store.get(1).sha256


# --- recompute ----------------------------------------------------------------------------


@pytest.mark.parametrize("micro_batch,grad", [(1, False), (2, False), (3, True)])
def test_recompute_two_updates_later_is_bitwise(engine, micro_batch, grad):
    records = generate(engine, 0, 3)
    advance(engine, 2, 3)
    report = recompute(engine, records, micro_batch=micro_batch, grad=grad)
    assert report["verdict"] == "pass", report
    assert report["versions"]["1"]["lag"] == 2
    assert report["versions"]["1"]["gate"]["bitwise_differing"] == 0
    # the current policy is another one, and it is back in place
    assert engine.policy.policy_witness() == (3, engine.store.get(3).sha256)


def test_the_updates_really_change_the_policy(engine):
    records = generate(engine)
    advance(engine, 2)
    scores = pol.score(engine.policy, records, [[0, 1]], profile_id="cpu")
    assert all(s.report["verdict"] == "fail" for s in scores)


def test_samples_of_several_versions_are_recomputed_separately(engine):
    records = generate(engine, 0)
    advance(engine, 2)
    records += generate(engine, 2)
    advance(engine, 3)
    records += generate(engine, 4)
    report = recompute(engine, records, micro_batch=2)
    assert report["verdict"] == "pass"
    assert {v: e["lag"] for v, e in report["versions"].items()} == {"1": 2, "2": 1, "3": 0}


# --- weight sync during a generation ------------------------------------------------------


def test_a_sync_in_flight_is_deferred_to_the_next_trajectory(engine):
    seen = []

    def sync(step):
        if step == 3:
            publish(engine.store, 2)
            seen.append(engine.sync(2))

    records = generate(engine, before_step=sync)
    assert seen == ["deferred"]
    assert [s["version"] for s in records[0].policy["steps"]] == [1] * STEPS
    assert engine.policy.version == 2  # installed when the batch ended
    advance(engine, 3)
    assert recompute(engine, records)["verdict"] == "pass"
    assert generate(engine, 5)[0].policy["version"] == 3


def test_a_deferred_version_survives_its_eviction(engine):
    """Many versions can be published during one batch: the batch must not be lost."""

    def publish_many(step):
        if step == 1:
            publish(engine.store, 2)
            assert engine.sync(2) == "deferred"
        elif step == 3:
            for v in (3, 4, 5):
                publish(engine.store, v)

    records = generate(engine, before_step=publish_many)
    assert 2 not in engine.store.versions()
    assert len(records) == 2 and engine.policy.version == 2


def test_a_mixed_version_trajectory_is_refused(engine):
    def swap(step):
        if step == 3:
            engine.policy.install(publish(engine.store, 2))

    records = generate(engine, before_step=swap)
    assert [s["version"] for s in records[0].policy["steps"]] == [1, 1, 1, 2, 2, 2]
    report = recompute(engine, records)
    assert report["verdict"] == "fail" and report["recomputed"] == 0
    assert {r["reason"] for r in report["refused"]} == {"mixed_version"}
    assert "step 3 ran version 2" in report["refused"][0]["detail"]


def test_weights_changed_behind_the_version_counter_are_seen(engine):
    """The per-step witness hashes the live tensors, not the version number."""

    def write(step):
        if step == 2:
            engine.policy.lora["video.B"] = engine.policy.lora["video.B"] + 1e-3

    records = generate(engine, before_step=write)
    assert {s["version"] for s in records[0].policy["steps"]} == {1}
    refused = recompute(engine, records)["refused"]
    assert {r["reason"] for r in refused} == {"mixed_version"}


# --- negative controls --------------------------------------------------------------------


def test_stale_sample_is_refused_and_the_others_are_not(engine):
    old = generate(engine, 0)
    advance(engine, 2, 3)
    fresh = generate(engine, 2)
    advance(engine, 4)
    report = recompute(engine, old + fresh)
    assert report["verdict"] == "fail"
    assert [(r["sample_id"], r["reason"]) for r in report["refused"]] == [
        (0, "stale"),
        (1, "stale"),
    ]
    assert report["versions"]["3"]["gate"]["verdict"] == "pass"


def test_wrong_version_is_refused_by_hash(engine):
    records = generate(engine)
    advance(engine, 2)
    report = recompute(engine, [edit(r, version=2) for r in records])
    assert {r["reason"] for r in report["refused"]} == {"hash_mismatch"}


def test_a_consistent_forgery_fails_the_gate(engine):
    """Version and hash both rewritten to another held version: only the recompute can tell."""

    records = generate(engine)
    advance(engine, 2)
    sha = engine.store.get(2).sha256
    report = recompute(engine, [edit(r, version=2, weights_sha256=sha) for r in records])
    assert not report["refused"] and report["verdict"] == "fail"
    gate = report["versions"]["2"]["gate"]
    assert {"inputs", "ratio"} <= {c["kind"] for c in gate["conditions"]}
    assert gate["first_divergence"]["step"] == 0


def test_tampered_snapshot_is_refused(engine):
    records = generate(engine)
    advance(engine, 2)
    held = engine.store.get(1).tensors["audio.B"]
    held.view(-1)[0] = torch.nextafter(held.view(-1)[0], torch.tensor(9.0))
    report = recompute(engine, records)
    assert {r["reason"] for r in report["refused"]} == {"tampered_snapshot"}


def test_another_base_model_and_a_broken_record_are_refused(engine):
    records = generate(engine)
    engine.store.base_sha256 = "0" * 64
    assert {r["reason"] for r in recompute(engine, records)["refused"]} == {"base_mismatch"}
    records[0].tensors.pop(schema.tensor_key(1, "mean", "audio"))
    assert recompute(engine, records)["refused"][0]["reason"] == "invalid_record"


def test_weights_are_restored_when_the_recompute_raises(engine, monkeypatch):
    records = generate(engine)
    advance(engine, 2)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ver, "ratio_gate", boom)
    with pytest.raises(RuntimeError, match="boom"):
        recompute(engine, records)
    assert engine.policy.version == 2


# --- version lag and staleness --------------------------------------------------------------


def staleness(engine, records, policy=None, **kw):
    return st.version_staleness(
        policy or engine.policy, records, engine.store, profile_id="cpu", **kw
    )


def zero(part):
    return (
        part["log_prob_difference"]["min"] == part["log_prob_difference"]["max"] == 0.0
        and part["ratio"]["min"] == part["ratio"]["max"] == 1.0
        and part["kl"]["max"] == 0.0
    )


def three_versions(engine):
    records = generate(engine, 0)
    advance(engine, 2)
    records += generate(engine, 2)
    advance(engine, 3)
    return records + generate(engine, 4)


def test_the_record_holds_the_lag_at_the_end_of_the_generation(engine):
    def sync(step):
        if step == 3:
            publish(engine.store, 2)
            engine.sync(2)

    assert generate(engine, 0)[0].policy["version_lag"] == 0
    late = generate(engine, 2, before_step=sync)
    assert [r.policy["version_lag"] for r in late] == [1, 1]
    assert recompute(engine, late)["verdict"] == "pass"
    # without a source of versions the lag is unknown, not zero
    bare = pol.rollout(engine.policy, requests(9, 1), WINDOW, profile_id="cpu")
    assert bare[0].policy["version_lag"] is None


@pytest.mark.parametrize("lag", [-1, 5])
def test_an_impossible_lag_is_refused(engine, lag):
    records = [edit(r, version_lag=lag) for r in generate(engine)]
    assert {r["reason"] for r in recompute(engine, records)["refused"]} == {"invalid_record"}


@pytest.mark.parametrize("micro_batch,grad", [(1, True), (2, False)])
def test_staleness_is_reported_by_lag_and_the_numerical_part_is_zero(engine, micro_batch, grad):
    report = staleness(engine, three_versions(engine), micro_batch=micro_batch, grad=grad)
    assert report["verdict"] == "pass" and report["same_version_zero"] is True
    assert list(report["lags"]) == ["0", "1", "2"]
    for lag, entry in report["lags"].items():
        assert entry["numerical_bitwise_differing"] == 0 and zero(entry["numerical"])
        assert zero(entry["staleness"]) == zero(entry["observed"]) == (lag == "0")
        assert entry["staleness"] == entry["observed"]  # no numerical part: all of it is staleness
    assert report["lags"]["2"]["staleness"]["kl"]["min"] > 0.0
    assert engine.policy.version == 3  # restored


def test_a_numerical_mismatch_is_not_called_staleness(engine):
    """Another kernel at the same version: lag 0 is numerical only, lag 2 shows both parts."""

    records = three_versions(engine)
    other = SyntheticLoraPolicy(num_steps=STEPS, kernel="desc")
    other.install(engine.store.get(3))
    report = staleness(engine, records, policy=other)
    assert report["verdict"] == "fail" and report["same_version_zero"] is False
    now, old = report["lags"]["0"], report["lags"]["2"]
    assert not now["numerical_exact"] and not zero(now["numerical"]) and zero(now["staleness"])
    assert not zero(old["numerical"]) and not zero(old["staleness"])
    assert old["staleness"]["kl"]["mean"] > 1e6 * old["numerical"]["kl"]["mean"]


def test_a_difference_the_metrics_round_away_still_fails(engine):
    records = generate(engine)
    other = SyntheticLoraPolicy(num_steps=STEPS, fault="perturbed_ulp", fault_step=5)
    other.install(engine.store.get(1))  # step 5 adds no noise, so it is in no metric
    report = staleness(engine, records, policy=other)
    assert zero(report["lags"]["0"]["numerical"])
    assert report["lags"]["0"]["numerical_bitwise_differing"] == 2
    assert report["verdict"] == "fail"


def test_staleness_without_same_version_samples_says_so(engine):
    records = generate(engine)
    advance(engine, 2)
    report = staleness(engine, records)
    assert report["same_version_zero"] is None and report["verdict"] == "pass"


def test_refused_samples_are_listed_and_fail_the_staleness_report(engine):
    records = three_versions(engine)
    advance(engine, 4)
    report = staleness(engine, records)
    assert {r["reason"] for r in report["refused"]} == {"stale"}
    assert report["verdict"] == "fail" and list(report["lags"]) == ["1", "2"]


def test_the_kl_is_the_gaussian_kl_per_element():
    old = {"mean": torch.zeros(1, 2, 4), "log_prob": torch.zeros(1)}
    new = {"mean": torch.full((1, 2, 4), 0.5), "log_prob": torch.tensor([0.25])}
    std = 0.2
    want = torch.distributions.kl_divergence(
        torch.distributions.Normal(old["mean"].double(), std),
        torch.distributions.Normal(new["mean"].double(), std),
    ).mean()
    got = st.metrics(old, new, std)
    assert got["kl"] == pytest.approx(float(want), rel=1e-12)
    assert got["log_prob_difference"] == 0.25
    assert got["ratio"] == float(torch.exp(torch.tensor(0.25)))


def test_a_record_without_a_policy_block_is_refused(engine):
    records = generate(engine)
    artifact = copy.deepcopy(records[0].artifact)
    del artifact["metadata"]["policy"]
    broken = pol.Record(schema.seal_dict(artifact), records[0].tensors)
    report = recompute(engine, [broken, records[1]])
    assert [(r["sample_id"], r["reason"]) for r in report["refused"]] == [(None, "invalid_record")]
    assert report["recomputed"] == 1 and report["verdict"] == "fail"


@pytest.mark.parametrize("side", ["rollout", "own", "latest"])
def test_a_fallback_with_equal_bits_fails_the_staleness_report(engine, side):
    """The witness names another kernel; the numbers cannot show it."""

    class Falls(type(engine.policy)):
        active = False

        def velocity(self, index, states, ids):
            out = super().velocity(index, states, ids)
            if self.active and (side != "own" or self.version == 1):
                if side != "latest" or self.version != 1:
                    self._ran["matmul"] = "reference_fallback"
            return out

    policy = engine.policy
    policy.__class__ = Falls
    policy.active = side == "rollout"
    records = generate(engine)
    policy.active = side != "rollout"
    advance(engine, 2)
    report = staleness(engine, records)
    entry = report["lags"]["1"]
    assert entry["numerical_bitwise_differing"] == 0 and report["verdict"] == "fail"
    assert any("reference_fallback" in p for p in entry["problems"])
    assert entry["numerical_exact"] is (side == "latest")
