# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Consistency tiers (bitwise / bounded / corrected) on the full MiniMax-H3.

The sampler is the stochastic CPS step of the verl-omni H3 recipe, video + audio. A rollout is
the request alone in the batch. Each stage runs in its own process:

1. ``calibrate``: rollout against its replay in a batch of two, on the calibration seeds only.
   Writes the ``bounded`` claim: for every stream and boundary, ``SAFETY`` times the largest
   value over seeds and steps of the *forced* replay, rounded up to two significant digits.
   Commit that file before stage 2. The free-running replay is measured but not bounded: on
   some seeds its error jumps by six orders of magnitude at one step, so any bound that covers
   it is empty (see :func:`_fork`).
   A claim declares its conditions: GPU architecture, precision, batch composition and
   parallel layout. Every run seals the ones it ran under.
2. ``rollout``: on the report seeds, capture and seal one rollout per claim.
3. ``verify``: load the sealed rollouts in a fresh process, replay and check every case of
   ``CASES``, including the over-claims that must be rejected. The bounded claim is pinned to
   the digest of the committed file.

The bounded claim is also held against the free-running replay, without an expected verdict:
``observed`` in the report says on how many seeds it happens to hold.

The candidate arm is RL-Kernel's kernels, the provider arm the provider's. A provider rollout
replayed by the candidate is a real train/rollout kernel mismatch: its size says nothing about
which arm is closer to the exact model (that needs an FP32 reference).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import tiers
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.adapters.h3_live import (
    BATCH,
    H3LiveAdapter,
    checkpoint_identity,
    h3_sigma_grids,
)

CALIBRATION_SEEDS = tuple(range(1001, 1017))
REPORT_SEEDS = (420539, 420540, 420541, 420542)
SAFETY = 4.0
JUMP = 1e-3
SHIFTS = {"video": 12.0, "audio": 3.0}
STREAMS = ("video", "audio")
# Metric of each bounded boundary (the noise std is byte-equal in every tier).
BOUNDED_METRIC = {
    "velocity": "rel_l2",
    tiers.PREV_SAMPLE_MEAN: tiers.MEAN_OVER_STD,
    "latent": "rel_l2",
}
SINGLE, BATCHED = BATCH["single"], BATCH["batched"]
# name: tier and the batch compositions it is claimed for.
CLAIMS = {
    "bitwise": ("bitwise", [SINGLE]),
    "bitwise_any_batch": ("bitwise", [SINGLE, BATCHED]),  # an over-claim on B200
    "bounded": ("bounded", [SINGLE, BATCHED]),
    "corrected": ("corrected", [SINGLE]),
}
# name: rollout arm, replay layout, replay mode, claim, expected verdict and tier reached.
# The replay arm is always the candidate.
CASES = {
    "bitwise_forced": ("candidate", "single", "forced", "bitwise", "pass", "bitwise"),
    "bitwise_free": ("candidate", "single", "free_running", "bitwise", "pass", "bitwise"),
    "bounded_forced": ("candidate", "batched", "forced", "bounded", "pass", "bounded"),
    "corrected_forced": ("provider", "single", "forced", "corrected", "pass", "corrected"),
    "over_bitwise": ("candidate", "batched", "forced", "bitwise_any_batch", "fail", "corrected"),
    "outside_conditions": ("candidate", "batched", "forced", "bitwise", "fail", None),
    "over_bounded": ("provider", "single", "forced", "bounded", "fail", "corrected"),
    "over_corrected_free": ("provider", "single", "free_running", "corrected", "fail", None),
}
OBSERVED = {"bounded_free": ("candidate", "batched", "free_running", "bounded")}


def _fork(report: dict, ref_t: dict, cand_t: dict) -> dict:
    """Where a free-running replay leaves the 1e-7 level, and whether a model input changed.

    The sampler keeps FP32 latents and the model reads them in BF16. While the FP32 difference
    stays inside one BF16 rounding interval, the model sees identical inputs. A changed BF16
    input is needed for a jump but does not always cause one. ``JUMP`` only labels this
    diagnostic; no verdict uses it.
    """

    def flips(step: int) -> int:
        return sum(
            int((ref_t[k].bfloat16() != cand_t[k].bfloat16()).sum())
            for k in (f"{step - 1}.latent.{s}" for s in STREAMS)
        )

    def error(step: int) -> float:
        keys = [f"{step}.velocity.{s}" for s in STREAMS]
        return max(
            float((cand_t[k].double() - ref_t[k].double()).norm() / ref_t[k].double().norm())
            for k in keys
        )

    steps = range(sum(k.endswith(".velocity.video") for k in ref_t))
    first = next((k for k in steps if k > 0 and flips(k)), None)
    before = [error(k) for k in steps if first is None or k < first]
    jump = next((k for k in steps if error(k) > JUMP), None)
    return {
        "reached": report["reached"],
        "first_step_with_changed_bf16_input": first,
        "changed_elements": 0 if first is None else flips(first),
        "velocity_rel_l2_max_before": max(before),
        "velocity_rel_l2_at_that_step": None if first is None else error(first),
        "jump_step": jump,
        "changed_elements_at_jump": None if not jump else flips(jump),
        "velocity_rel_l2_at_jump": None if jump is None else error(jump),
    }


def _round_up(value: float) -> float:
    """Two significant digits, rounded up."""

    exponent = math.floor(math.log10(value)) - 1
    return float(f"{math.ceil(value / 10**exponent)}e{exponent}")


def _conditions(batches: list[str]) -> dict[str, list[str]]:
    major, minor = torch.cuda.get_device_capability(0)
    return {
        "arch": [f"sm{major}{minor}"],
        "precision": ["bfloat16"],
        "batch": batches,
        "parallel": ["none"],
    }


def _claim(name: str, bounded: dict) -> dict:
    tier, batches = CLAIMS[name]
    if tier == "bounded":
        return bounded
    return tiers.declare({s: {"tier": tier} for s in STREAMS}, _conditions(batches))


class Runner:
    def __init__(self, checkpoint: Path, steps: int) -> None:
        from diffusers import MiniMaxH3Transformer3DModel

        from tools.validation.models.h3_full_model import packed_inputs

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.steps = steps
        self.identity = checkpoint_identity(checkpoint)
        self.grids = h3_sigma_grids(steps, SHIFTS)
        self.model = (
            MiniMaxH3Transformer3DModel.from_pretrained(
                str(checkpoint / "transformer"),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .to("cuda")
            .eval()
        )
        self.base = {
            k: (v.detach() if torch.is_tensor(v) else v) for k, v in packed_inputs("cuda").items()
        }

    def adapter(self, arm: str, seed: int, layout: str = "single") -> H3LiveAdapter:
        gen = torch.Generator().manual_seed(seed)
        noise = {
            "video": torch.randn(self.base["hidden_states"].shape, generator=gen).cuda(),
            "audio": torch.randn(self.base["audio_hidden_states"].shape, generator=gen).cuda(),
        }
        return H3LiveAdapter(
            self.model,
            self.base,
            noise,
            model_identity={**self.identity, "seed": seed},
            sigma_grids=self.grids,
            layout=layout,
            execution=arm,
            sampler="cps",
            noise_seed=seed,
        )

    @staticmethod
    def profile(adapter: H3LiveAdapter, claim: dict | None) -> dict:
        extra: dict = {"dtype": "bfloat16", tiers.RUN_CONDITIONS_KEY: adapter.run_conditions()}
        if claim is not None:
            extra[tiers.PROFILE_KEY] = claim
        return rp.build_profile(
            f"h3_{adapter.execution}_bf16", dispatch=adapter.declared_dispatch, extra=extra
        )

    def rollout(self, arm: str, seed: int, claim: dict | None) -> tuple[dict, dict]:
        adapter = self.adapter(arm, seed)
        label = f"{arm}-{seed}"
        return rp.capture(adapter, self.profile(adapter, claim), num_steps=self.steps, label=label)

    def replay(self, rollout: tuple, seed: int, layout: str, mode: str, claim: dict | None):
        adapter = self.adapter("candidate", seed, layout)
        return rp.replay(
            adapter,
            *rollout,
            mode=mode,
            profile=self.profile(adapter, claim),
            label=f"candidate-{layout}-{mode}-{seed}",
        )[1:]


def _environment() -> dict:
    from rl_engine.backends.extension import _C

    return {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "extension": str(_C.__file__),
    }


def calibrate(run: Runner, output: Path) -> None:
    worst: dict = {s: {b: 0.0 for b in BOUNDED_METRIC} for s in STREAMS}
    for seed in CALIBRATION_SEEDS:
        rollout = run.rollout("candidate", seed, None)
        for mode in rp.MODES:
            cand, cand_t = run.replay(rollout, seed, "batched", mode, None)
            report = cmp.verify_tier(
                rollout[0], cand, reference_tensors=rollout[1], candidate_tensors=cand_t
            )
            if report["verdict"] != "unclaimed":
                raise RuntimeError(f"calibration seed {seed}: {report['reasons']}")
            row = {}
            for s in STREAMS:
                for b, metric in BOUNDED_METRIC.items():
                    got = report["streams"][s]["measured"][b][metric]["max"]
                    row[f"{s}.{b}"] = got
                    if mode == "forced":
                        worst[s][b] = max(worst[s][b], got)
            print("calibrate", seed, mode, json.dumps(row), flush=True)
            if mode == "free_running":
                print("fork", seed, json.dumps(_fork(report, rollout[1], cand_t)), flush=True)
    claim = tiers.declare(
        {
            s: {
                "tier": "bounded",
                "bounds": {
                    b: {metric: _round_up(SAFETY * worst[s][b])}
                    for b, metric in BOUNDED_METRIC.items()
                },
            }
            for s in STREAMS
        },
        _conditions(CLAIMS["bounded"][1]),
    )
    payload = {
        "scope": {
            "model": run.identity,
            "input": "h3_full_model.packed_inputs (4 text, 4 video, 4 audio rows)",
            "profile": "h3_candidate_bf16",
            "comparison": "request alone vs row 1 of a batch of two",
            "sampler": "cps",
            "num_steps": run.steps,
            "shifts": SHIFTS,
            "torch": torch.__version__,
        },
        "calibration": {
            "seeds": list(CALIBRATION_SEEDS),
            "replay": "forced",
            "rule": f"{SAFETY:g} x the largest value, rounded up to two significant digits",
            "largest": worst,
        },
        "claim": claim,
        "claim_sha256": tiers.claim_sha256(claim),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "bounds.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def _load_bounds(path: Path, run: Runner) -> dict:
    payload = json.loads(path.read_text())
    if tiers.claim_sha256(payload["claim"]) != payload["claim_sha256"]:
        raise ValueError("the declared bounds do not match their digest")
    scope = payload["scope"]
    arch = payload["claim"]["conditions"]["arch"]
    here = (run.steps, run.identity, _conditions([SINGLE])["arch"])
    if (scope["num_steps"], scope["model"], arch) != here:
        raise ValueError("these bounds were calibrated for another step count, GPU or model")
    if set(payload["calibration"]["seeds"]) & set(REPORT_SEEDS):
        raise ValueError("calibration and report seeds overlap")
    return payload


def rollout(run: Runner, output: Path, bounds: dict) -> None:
    for seed in REPORT_SEEDS:
        for arm, claim in sorted({(c[0], c[3]) for c in CASES.values()}):
            artifact, tensors = run.rollout(arm, seed, _claim(claim, bounds["claim"]))
            name = output / f"rollout-{arm}-{claim}-{seed}"
            name.with_suffix(".json").write_text(json.dumps(artifact, sort_keys=True) + "\n")
            save_file(
                {k: v.contiguous() for k, v in tensors.items()}, name.with_suffix(".safetensors")
            )
            print("rollout", arm, claim, seed, artifact["artifact_sha256"], flush=True)


def verify(run: Runner, output: Path, bounds: dict) -> bool:
    result: dict = {
        "environment": _environment(),
        "steps": run.steps,
        "claim_sha256": bounds["claim_sha256"],
        "cases": {},
        "not_run": ["candidate_strict: strict boundary rows are SM90-only", "H100", "ROCm"],
    }
    ok = True

    def check(arm: str, layout: str, mode: str, claimed: str, seed: int):
        path = output / f"rollout-{arm}-{claimed}-{seed}"
        ref = json.loads(path.with_suffix(".json").read_text())
        ref_t = load_file(path.with_suffix(".safetensors"))
        claim = _claim(claimed, bounds["claim"])
        cand, cand_t = run.replay((ref, ref_t), seed, layout, mode, claim)
        kwargs = {"reference_tensors": ref_t, "candidate_tensors": cand_t}
        pin = tiers.claim_sha256(claim)
        return cmp.verify_tier(ref, cand, expected_claim_sha256=pin, **kwargs), ref, cand, kwargs

    for name, (*setup, verdict, reached) in CASES.items():
        result["cases"][name] = rows = {}
        for seed in REPORT_SEEDS:
            report, ref, cand, kwargs = check(*setup, seed)
            report["as_expected"] = (report["verdict"], report["reached"]) == (verdict, reached)
            ok &= report["as_expected"]
            rows[str(seed)] = report
            where = report["first_violation"] or report["first_divergence"] or report["reasons"]
            print(name, seed, report["verdict"], report["reached"], where, flush=True)
            if name == "bounded_forced":  # a bound loosened after sealing must not verify
                edited = copy.deepcopy(ref)
                entry = edited["profile"][tiers.PROFILE_KEY]["streams"]["video"]
                entry["bounds"]["velocity"]["rel_l2"] = 1.0
                bad = cmp.verify_tier(edited, cand, **kwargs)
                bad["as_expected"] = bad["verdict"] == "fail" and bad["reached"] is None
                ok &= bad["as_expected"]
                result["cases"].setdefault("edited_bound", {})[str(seed)] = bad
                print("edited_bound", seed, bad["verdict"], bad["reasons"], flush=True)
    result["observed"] = {}
    for name, setup in OBSERVED.items():
        result["observed"][name] = rows = {}
        for seed in REPORT_SEEDS:
            report, _, _, kwargs = check(*setup, seed)
            report["fork"] = _fork(report, *kwargs.values())
            rows[str(seed)] = report
            print("observed", name, seed, report["verdict"], json.dumps(report["fork"]), flush=True)
    result["all_as_expected"] = ok
    (output / "tiers-report.json").write_text(json.dumps(result, indent=1) + "\n")
    print("all_as_expected", ok)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "rollout", "verify"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument(
        "--bounds", type=Path, default=Path(__file__).with_name("h3_consistency_bounds.json")
    )
    args = parser.parse_args()
    run = Runner(args.checkpoint, args.steps)
    if args.stage == "calibrate":
        calibrate(run, args.output)
        return
    bounds = _load_bounds(args.bounds, run)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "rollout":
        rollout(run, args.output, bounds)
    elif not verify(run, args.output, bounds):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
