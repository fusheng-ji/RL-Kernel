# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Loss inputs of likelihood-free diffusion losses: clean records pass, planted faults do not.

Two small recipes on the synthetic CPU policy, with the loss forms of DiffusionNFT and DMD2.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import loss_inputs as li
from rl_engine.contracts.trajectory import schema
from rl_engine.validation.trajectory import loss_replay as lr
from rl_engine.validation.trajectory import policy as pol
from rl_engine.validation.trajectory import versioned as ver
from tests.contracts.synthetic_policy import NOISE_LEVEL, SyntheticLoraPolicy, synthetic_lora

STEPS = 6
UPDATE = 5
# Role -> version in update 5. The rollout runs the behaviour role's version.
SCHEDULE = {
    "nft": {"student": 4, "old": 3, "reference": 0},
    "dmd2": {"student": 3, "teacher": 0, "critic": 7},
}
BEHAVIOUR = {"nft": "old", "dmd2": "student"}
SEED = {"student": 0, "old": 0, "reference": 0, "teacher": 100, "critic": 200}


class Recipe:
    """One update over two samples and two terms per sample."""

    def __init__(self, name):
        self.name, self.behaviour = name, BEHAVIOUR[name]
        self.schedule = SCHEDULE[name]
        self.policy = SyntheticLoraPolicy(num_steps=STEPS)
        self.streams = self.policy.streams
        base = dg.json_sha256(self.policy.base_model())
        self.stores = {}
        for role in self.schedule:
            store = self.stores[role] = ver.LoraSnapshotStore(base, max_staleness=9)
            for v in range(8):
                on = 0.0 if role == "reference" else 1.0  # the reference is the base model
                lora = {k: on * t for k, t in synthetic_lora(SEED[role] + v).items()}
                store.publish(v, lora, 0.5)
        self.ledger = {
            role: {v: s.get(v).sha256 for v in s.versions()} for role, s in self.stores.items()
        }
        self.grids = {s: torch.tensor(g) for s, g in self.policy.sigma_grids().items()}

    def rollout(self, version=None):
        version = self.schedule[self.behaviour] if version is None else version
        self.policy.install(self.stores[self.behaviour].get(version))
        requests = [pol.Request(sample_id=i, seed=7) for i in range(2)]
        return pol.rollout(self.policy, requests, pol.SDEWindow((), NOISE_LEVEL), profile_id="cpu")

    def forward(self, role, x, model_index, version=None):
        version = self.schedule[role] if version is None else version
        self.policy.install(self.stores[role].get(version))
        return self.policy.velocity(model_index, x, [0])

    def noised(self, x0, noise, index):
        out = {}
        for s in self.streams:
            sigma = self.grids[s][index]
            out[s] = (1.0 - sigma) * x0[s] + sigma * noise[s]
        return out

    def loss(self, *, x0, noise, index, state, reward, use):
        """The recipe's loss. ``use`` holds what the forwards really run (role, version, step)."""

        xt = self.noised(x0, noise, use.get("noise_index", index))
        at = use.get("model_index", index)
        run = {
            role: self.forward(*use.get(role, (role,))[:1], xt, at, *use.get(role, (role,))[1:])
            for role in self.schedule
            if not (self.name == "dmd2" and role == "student")
        }
        total, outputs = torch.zeros(()), {}
        for s in self.streams:
            sigma = self.grids[s][index]
            if self.name == "nft":
                new, old, ref = run["student"][s], run["old"][s], run["reference"][s]
                plus = xt[s] - sigma * (0.1 * new + 0.9 * old)
                minus = xt[s] - sigma * (1.1 * old - 0.1 * new)
                fit = [(p - x0[s]).square().mean() for p in (plus, minus)]
                total = total + reward * fit[0] + (1 - reward) * fit[1]
                total = total + 1e-4 * (new - ref).square().mean()
            else:
                role, *version = use.get("student", ("student",))
                step = state["step"]
                begin = {k: state[k] for k in self.streams}
                v = self.forward(role, begin, step, *version)[s]
                mine = begin[s] - self.grids[s][step] * v
                real, fake = (xt[s] - sigma * run[r][s] for r in ("teacher", "critic"))
                grad = (fake - real) / (mine - real).abs().mean()
                total = total + 0.5 * (mine - (mine - grad)).square().mean()
                outputs[f"student.{s}"] = v
            outputs.update({f"{role}.{s}": v[s] for role, v in run.items()})
        return {**outputs, "loss": total}

    def tensors(self, records, row, step=STEPS - 1):
        """One sample's state after ``step``, in the rollout's layout."""

        return {s: records[row].tensors[schema.tensor_key(step, "latent", s)] for s in self.streams}

    def train(self, *, fault=None, rollout_version=None):
        """Artifacts and tensors of one update. ``fault`` changes one thing of every term."""

        records = self.rollout(rollout_version)
        g = torch.Generator().manual_seed(11)
        out = []
        shared = None
        for row, record in enumerate(records):
            rec = li.LossInputRecorder(self.name, behaviour_role=self.behaviour, keep_tensors=True)
            x0 = self.tensors(records, row)
            for term, index in enumerate((1, 3)):
                noise = {s: torch.randn(t.shape, generator=g) for s, t in x0.items()}
                shared = shared or noise
                state = {"step": 2, **self.tensors(records, row, 1)}
                weights = {r: (v, self.ledger[r][v]) for r, v in self.schedule.items()}
                use: dict = {}
                given = {"x0": x0, "noise": noise, "index": index, "state": state}
                if fault == "x0_of_another_sample":
                    given["x0"] = self.tensors(records, 1 - row)
                elif fault == "x0_before_the_last_step":
                    given["x0"] = self.tensors(records, row, STEPS - 2)
                elif fault == "one_noise_for_all":
                    given["noise"] = shared
                elif fault == "state_of_another_step":
                    given["state"] = {"step": 2, **self.tensors(records, row, 2)}
                elif fault == "stale_student":
                    use["student"] = ("student", self.schedule["student"] - 1)
                    v = self.schedule["student"] - 1
                    weights["student"] = (v, self.ledger["student"][v])
                elif fault == "wrong_bytes":
                    weights["old"] = (3, self.ledger["old"][2])
                elif fault == "never_published":
                    weights["old"] = (42, self.ledger["old"][3])
                elif fault == "other_draw_in_the_forward":
                    use["noise"] = {s: t.flip(1) for s, t in noise.items()}
                elif fault == "other_timestep_in_the_forward":
                    use.update(noise_index=index + 1, model_index=index + 1)
                elif fault == "model_timestep_off_by_one":
                    use["model_index"] = index + 1
                elif isinstance(fault, dict):  # role -> what its forward really runs
                    use.update(fault)
                reward = torch.tensor(0.25 + 0.5 * row)
                outputs = self.loss(
                    x0=given["x0"],
                    noise=use.pop("noise", given["noise"]),
                    index=index,
                    state=given["state"],
                    reward=reward,
                    use=use,
                )
                extra = {}
                if self.name == "dmd2":
                    extra["rollout_states"] = {s: (1, given["state"][s]) for s in self.streams}
                rec.add(
                    update=UPDATE,
                    x0=given["x0"],
                    times={
                        s: (1000 * float(self.grids[s][index]), float(self.grids[s][index]))
                        for s in self.streams
                    },
                    draws=given["noise"],
                    weights=weights,
                    outputs=outputs,
                    inputs={"reward_prob": reward},
                    **extra,
                )
                assert rec.terms[term]["update"] == UPDATE
            out.append((rec.attach(record.artifact), rec.tensors))
        return out

    def evaluate(self, term, inputs):
        sigma = dg.f32_from_hex(term["times"]["video"]["sigma"])
        index = int((self.grids["video"] - sigma).abs().argmin())
        use = {role: (role, w["version"]) for role, w in term["weights"].items()}
        return self.loss(
            x0=inputs["x0"],
            noise=inputs["draws"],
            index=index,
            state={"step": 2, **inputs["rollout_states"]},
            reward=inputs["inputs"]["reward_prob"],
            use=use,
        )

    def check(self, trained, **kw):
        kw = {"ledger": self.ledger, "expected": {UPDATE: self.schedule}.__getitem__, **kw}
        return lr.check_inputs([a for a, _ in trained], **kw)

    def replay(self, trained):
        return [lr.replay_losses(a, t, self.evaluate) for a, t in trained]


@pytest.fixture(params=["nft", "dmd2"])
def recipe(request):
    return Recipe(request.param)


def reasons(report):
    return {p["reason"] for p in report["problems"]}


def test_clean_update_passes_and_the_loss_has_the_same_bits(recipe):
    trained = recipe.train()
    report = recipe.check(trained)
    assert report == {"passed": True, "samples": 2, "terms": 4, "problems": []}
    fresh = Recipe(recipe.name)  # nothing left over from the training side
    for replayed in fresh.replay(trained):
        assert replayed == {"passed": True, "compared": 2, "problems": []}


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("x0_of_another_sample", "wrong_x0"),
        ("x0_before_the_last_step", "wrong_x0"),
        ("one_noise_for_all", "reused_draw"),
        ("stale_student", "wrong_version"),
    ],
)
def test_a_wrong_input_is_found_without_a_forward(recipe, fault, reason):
    trained = recipe.train(fault=fault)
    report = recipe.check(trained)
    assert not report["passed"]
    # In DMD2 the student is also the behaviour policy.
    allowed = {reason, "wrong_policy"} if recipe.behaviour == "student" else {reason}
    assert reason in reasons(report) <= allowed
    # The loss is right for the inputs it was given: a recompute alone would pass.
    assert all(r["passed"] for r in recipe.replay(trained))


@pytest.mark.parametrize(
    "fault",
    [
        "other_draw_in_the_forward",
        "other_timestep_in_the_forward",
        "model_timestep_off_by_one",
    ],
)
def test_a_forward_that_ignores_its_inputs_is_found_by_the_recompute(recipe, fault):
    trained = recipe.train(fault=fault)
    assert recipe.check(trained)["passed"]  # the recorded inputs are the right ones
    for replayed in recipe.replay(trained):
        assert reasons(replayed) == {"output_mismatch"}


@pytest.mark.parametrize(
    ("name", "ran", "first"),
    [
        ("nft", {"student": ("old",)}, "student.video"),  # the adapter was not switched back
        ("nft", {"old": ("student",)}, "old.video"),
        ("nft", {"reference": ("student",)}, "reference.video"),  # the adapter was not disabled
        ("nft", {"student": ("student", 3)}, "student.video"),
        ("dmd2", {"teacher": ("critic",)}, "teacher.video"),
        ("dmd2", {"critic": ("critic", 6)}, "critic.video"),
        ("dmd2", {"student": ("student", 2)}, "student.video"),
    ],
)
def test_the_recompute_names_the_role_that_ran_other_weights(name, ran, first):
    recipe = Recipe(name)
    trained = recipe.train(fault=ran)
    assert recipe.check(trained)["passed"]
    for replayed in recipe.replay(trained):
        assert reasons(replayed) == {"output_mismatch"}
        assert {p["what"] for p in replayed["problems"]} == {first}


def test_a_rollout_from_another_version_is_the_wrong_policy(recipe):
    report = recipe.check(recipe.train(rollout_version=1))
    assert reasons(report) == {"wrong_policy"}
    assert "the rollout ran version 1" in report["problems"][0]["why"]


def test_weights_that_are_not_the_claimed_version():
    recipe = Recipe("nft")
    assert reasons(recipe.check(recipe.train(fault="wrong_bytes"))) == {
        "hash_mismatch",
        "wrong_policy",
    }
    assert reasons(recipe.check(recipe.train(fault="never_published"))) == {
        "unknown_version",
        "wrong_version",
        "wrong_policy",
    }


def test_dmd2_must_restart_from_the_state_the_rollout_was_in():
    recipe = Recipe("dmd2")
    report = recipe.check(recipe.train(fault="state_of_another_step"))
    assert reasons(report) == {"wrong_state"}


def test_without_a_schedule_a_stale_student_passes():
    recipe = Recipe("nft")
    trained = recipe.train(fault="stale_student")
    assert recipe.check(trained, expected=None)["passed"]


def test_a_missing_role_is_reported():
    recipe = Recipe("nft")
    trained = recipe.train()
    report = recipe.check(trained, expected=lambda update: {**recipe.schedule, "judge": 1})
    assert {(p["reason"], p["what"]) for p in report["problems"]} == {("wrong_version", "judge")}


def test_shared_noise_can_be_allowed():
    recipe = Recipe("nft")
    trained = recipe.train(fault="one_noise_for_all")
    assert recipe.check(trained, unique_draws=False)["passed"]


def without_sample_ids(trained):
    out = []
    for artifact, tensors in trained:
        rollout = copy.deepcopy(li.detach(artifact))
        del rollout["metadata"]["policy"]["sample_id"]
        rollout = schema.seal_dict(rollout)
        field = {**artifact[li.ARTIFACT_KEY], "rollout_sha256": rollout["artifact_sha256"]}
        out.append((schema.seal_dict({**rollout, li.ARTIFACT_KEY: field}), tensors))
    return out


def test_reused_noise_is_found_without_sample_ids():
    recipe = Recipe("nft")
    assert recipe.check(without_sample_ids(recipe.train()))["passed"]
    trained = recipe.train(fault="one_noise_for_all")
    first_terms = []
    for artifact, tensors in without_sample_ids(trained):
        field = {**artifact[li.ARTIFACT_KEY], "terms": artifact[li.ARTIFACT_KEY]["terms"][:1]}
        first_terms.append((schema.seal_dict({**artifact, li.ARTIFACT_KEY: field}), tensors))
    report = recipe.check(first_terms)  # term 0 of two samples, the same noise
    assert reasons(report) == {"reused_draw"}


def test_a_hook_may_record_only_the_first_and_last_step(recipe):
    artifact, _ = recipe.train()[0]
    rollout = copy.deepcopy(li.detach(artifact))
    policy = rollout["metadata"]["policy"]
    kept = ("version", "weights_sha256")
    policy["steps"] = [{k: policy["steps"][i][k] for k in kept} for i in (0, -1)]
    rollout = schema.seal_dict(rollout)
    field = {**artifact[li.ARTIFACT_KEY], "rollout_sha256": rollout["artifact_sha256"]}
    assert recipe.check([(schema.seal_dict({**rollout, li.ARTIFACT_KEY: field}), {})])["passed"]


def test_the_field_keeps_the_rollout_hash_and_other_artifacts(recipe):
    record = recipe.rollout()[0]
    before = record.artifact["artifact_sha256"]
    rec = li.LossInputRecorder("x", behaviour_role="old")
    with pytest.raises(ValueError, match="at least one term"):
        rec.attach(record.artifact)
    artifact, _ = recipe.train()[0]
    schema.verify(artifact)
    assert li.detach(artifact)["artifact_sha256"] == artifact[li.ARTIFACT_KEY]["rollout_sha256"]
    assert record.artifact["artifact_sha256"] == before
    with pytest.raises(ValueError, match="already has loss inputs"):
        rec.attach(artifact)


def test_edited_records_are_refused(recipe):
    trained = recipe.train()
    artifact, tensors = trained[0]

    edited = copy.deepcopy(artifact)
    edited[li.ARTIFACT_KEY]["terms"][0]["update"] = 6
    assert reasons(recipe.check([(edited, {})])) == {"invalid_record"}  # the seal is broken

    other = copy.deepcopy(artifact)
    other["label"] = "renamed"
    assert reasons(recipe.check([(schema.seal_dict(other), {})])) == {"rollout_changed"}

    plain = {k: v for k, v in artifact.items() if k != li.ARTIFACT_KEY}
    assert reasons(recipe.check([(schema.seal_dict(plain), {})])) == {"invalid_record"}
    assert not recipe.check([])["passed"]

    swapped = {**tensors, li.term_key(0, "x0", "video"): tensors[li.term_key(0, "draws", "video")]}
    replayed = lr.replay_losses(artifact, swapped, recipe.evaluate)
    assert {(p["term"], p["reason"], p["what"]) for p in replayed["problems"]} == {
        (0, "invalid_record", "x0.video")
    }
    assert replayed["compared"] == 1
    assert not lr.replay_losses(artifact, tensors, recipe.evaluate, terms=[])["passed"]


def test_weights_that_changed_during_the_rollout(recipe):
    artifact, _ = recipe.train()[0]
    mixed = li.detach(artifact)
    mixed = copy.deepcopy(mixed)
    mixed["metadata"]["policy"]["steps"][3]["version"] = 1
    mixed = schema.seal_dict(mixed)
    record = copy.deepcopy(artifact[li.ARTIFACT_KEY])
    record["rollout_sha256"] = mixed["artifact_sha256"]
    sealed = schema.seal_dict({**mixed, li.ARTIFACT_KEY: record})
    assert reasons(recipe.check([(sealed, {})])) == {"mixed_version"}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (dict(outputs={}), "records no loss"),
        (dict(x0={}), "needs x0"),
        (dict(times={}), "at least one time"),
        (dict(weights={"student": (1, "a")}), "weights of 'old'"),
        (dict(update="6"), "update is an integer"),
    ],
)
def test_incomplete_terms_are_refused(change, match):
    one = torch.ones(2)
    term = dict(
        update=6,
        x0={"image": one},
        times={"train": (500.0, 0.5)},
        draws={"noise": one},
        weights={"old": (1, "a")},
        outputs={"loss": one.sum()},
    )
    li.LossInputRecorder("nft", behaviour_role="old").add(**term)
    with pytest.raises(ValueError, match=match):
        li.LossInputRecorder("nft", behaviour_role="old").add(**{**term, **change})


def test_malformed_fields_are_refused():
    recipe = Recipe("nft")
    record = recipe.train()[0][0][li.ARTIFACT_KEY]
    cases = SimpleNamespace(
        extra_key=lambda r: r.update(note=1),
        convention=lambda r: r.update(digest_convention="x"),
        no_terms=lambda r: r.update(terms=[]),
        entry=lambda r: r["terms"][0]["x0"]["video"].pop("dtype"),
        time=lambda r: r["terms"][0]["times"]["video"].pop("sigma"),
        role=lambda r: r["terms"][0]["weights"]["old"].pop("version"),
        group=lambda r: r["terms"][0].update(draws=[]),
        term=lambda r: r["terms"][0].pop("draws"),
    )
    li.validate(record)
    for name, edit in vars(cases).items():
        broken = copy.deepcopy(record)
        edit(broken)
        with pytest.raises(ValueError):
            li.validate(broken)
            pytest.fail(name)


def test_a_recorded_loss_that_is_not_finite_does_not_pass(recipe, monkeypatch):
    clean = Recipe.loss
    monkeypatch.setattr(
        Recipe, "loss", lambda *a, **kw: {**clean(*a, **kw), "loss": torch.tensor(float("nan"))}
    )
    for replayed in recipe.replay(recipe.train()):
        assert not replayed["passed"] and reasons(replayed) == {"output_not_finite"}
        assert {p["what"] for p in replayed["problems"]} == {"loss"}
