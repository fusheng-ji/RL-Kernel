# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned trajectories: snapshot window, recompute at an older version, refusals."""

from __future__ import annotations

import copy

import pytest
import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.validation.trajectory import policy as pol
from rl_engine.validation.trajectory import versioned as ver
from rl_engine.validation.trajectory.synthetic_policy import SyntheticLoraPolicy, synthetic_lora

STEPS = 6
WINDOW = pol.SDEWindow(steps=(1, 2, 3))


def requests(first: int, n: int = 2):
    return [pol.Request(sample_id=first + i, seed=7) for i in range(n)]


def new_store(policy, max_staleness=2):
    return ver.LoraSnapshotStore(
        dg.json_sha256(pol.base_identity(policy.describe_model())), max_staleness=max_staleness
    )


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
    with pytest.raises(ver.SnapshotRefused) as stale:
        store.get(1)
    assert stale.value.reason == "stale"
    with pytest.raises(ver.SnapshotRefused) as unknown:
        store.get(9)
    assert unknown.value.reason == "unknown_version"
    with pytest.raises(ver.SnapshotRefused) as wrong:
        store.get(3, store.get(2).sha256)
    assert wrong.value.reason == "hash_mismatch"
    with pytest.raises(ValueError):
        publish(store, 4)
    one = sum(t.numel() * 4 for t in synthetic_lora(0).values())
    assert store.nbytes() == 3 * one  # bounded: max_staleness + 1 snapshots


def test_published_weights_are_copies(engine):
    tensors = synthetic_lora(2)
    snapshot = engine.store.publish(2, tensors, 0.5)
    tensors["video.A"].add_(1)
    assert engine.store.get(2, snapshot.sha256) is snapshot


def test_the_hash_covers_names_bytes_and_scale():
    t = synthetic_lora(1)
    sha = ver.snapshot_sha256(t, 0.5)
    assert sha != ver.snapshot_sha256(t, 0.25)
    assert sha != ver.snapshot_sha256({**t, "video.A": -t["video.A"]}, 0.5)
    renamed = {("x" + k if k == "video.A" else k): v for k, v in t.items()}
    assert sha != ver.snapshot_sha256(renamed, 0.5)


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


def test_a_mixed_version_trajectory_is_refused(engine):
    engine.on_sync = "swap"

    def sync(step):
        if step == 3:
            publish(engine.store, 2)
            assert engine.sync(2) == "installed"

    records = generate(engine, before_step=sync)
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
