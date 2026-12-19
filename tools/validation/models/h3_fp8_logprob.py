# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""What FP8 blocks do to the H3 CPS step's log-probability and KL (G7 / N3, step 3).

Per-step velocity drift says how far two arms are apart; an RL run cares what that does to
the quantity it optimises. This reads two trajectories captured by
``h3_fp8_trajectory.py --bf16-reference`` — the unquantized BF16 arm and the FP8 arm replayed
*forced* on the BF16 states, so both velocities are evaluated at the same ``x_t`` — and scores
them through the H3 CPS transition
(:mod:`rl_engine.models.minimax_h3.transition`, ``sde_type="cps"``, ``noise_level=0.8``, the
verl-omni recipe):

* the behaviour policy is BF16: ``x_prev = mean_bf16 + std * eps`` with the batch-invariant
  per-sample ``eps`` of :func:`~rl_engine.models.minimax_h3.transition.step_noise`;
* both arms score that same ``x_prev``, giving ``log_prob`` in the scheduler's convention (the
  mean of ``-(x_prev - mean)^2``, no normaliser) and their difference, which is what an
  importance ratio would be built from;
* both arms have the same ``std`` — it depends on ``sigma_prev`` alone, not on the policy — so
  the KL between the two Gaussians is exactly ``|mean_bf16 - mean_fp8|^2 / (2 std^2)``, reported
  summed over elements (nats per sample) and per element.

The last step has ``sigma_prev == 0``: the transition is deterministic there, the KL is not
defined and is reported as ``null``.

Reward, loss and convergence are NOT measured here: they need training runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from rl_engine.contracts.trajectory import schema
from rl_engine.models.minimax_h3 import transition as tr

STREAMS = ("video", "audio")


def _load(directory: Path, name: str) -> tuple[dict, dict]:
    artifact = json.loads((directory / f"{name}.json").read_text())
    return artifact, load_file(str(directory / f"{name}.safetensors"))


def _grid(artifact: dict, stream: str) -> list[float]:
    return [float.fromhex(v) for v in artifact["sigma_grids"][stream]]


def _state(artifact: dict, tensors: dict, step: int, stream: str, device: str) -> torch.Tensor:
    """The state the velocity of ``step`` was evaluated at.

    Always the *reference's* state: the candidate is a forced replay, so that is the state it
    was fed, while its own recorded latent is its output and differs by construction.
    """

    key = schema.tensor_key(step - 1 if step else schema.INITIAL_STEP, "latent", stream)
    return tensors[key].to(device=device, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, required=True, help="a --bf16-reference run's output"
    )
    parser.add_argument("--reference", default="bf16-reference")
    parser.add_argument("--candidate", default="fp8-forced-on-bf16")
    parser.add_argument("--seed", type=int, default=420539)
    parser.add_argument("--noise-level", type=float, default=tr.NOISE_LEVEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--device",
        default="cuda",
        help="the fixed-order row mean the log-prob uses is a Triton kernel, so CUDA",
    )
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("no CUDA device: the H3 log-prob's fixed-order row mean needs one")

    ref, ref_t = _load(args.results, args.reference)
    cand, cand_t = _load(args.results, args.candidate)
    if ref["num_steps"] != cand["num_steps"]:
        raise ValueError("the two arms have different step counts")
    if ref["initial_state"] != cand["initial_state"]:
        raise ValueError("the two arms did not start from the same state")
    result: dict = {
        "contract": tr.CONTRACT,
        "sde_type": tr.SDE_TYPE,
        "noise_level": args.noise_level,
        "reference": {"label": ref["label"], "artifact_sha256": ref["artifact_sha256"]},
        "candidate": {"label": cand["label"], "artifact_sha256": cand["artifact_sha256"]},
        "log_prob_convention": "mean of -(x_prev - mean)^2 over the sample (no normaliser)",
        "steps": [],
        "not_run": ["reward", "loss", "convergence: they need training runs"],
    }
    for step in range(ref["num_steps"]):
        entry: dict = {"step": step}
        for stream in STREAMS:
            grid = _grid(ref, stream)
            sigmas = torch.tensor(grid, dtype=torch.float32, device=args.device)
            sample = _state(ref, ref_t, step, stream, args.device)
            key = schema.tensor_key(step, "velocity", stream)
            v_ref = ref_t[key].to(device=args.device, dtype=torch.float32)
            v_cand = cand_t[key].to(device=args.device, dtype=torch.float32)
            noise = tr.step_noise(
                args.seed, step, 0, stream, tuple(sample.shape), device=args.device
            )
            x_prev, _, mean_ref, std, _ = tr.h3_sample_previous_step(
                sample, v_ref, sigmas, step, noise_level=args.noise_level, noise=noise
            )
            _, logp_ref, _, _, _ = tr.h3_sample_previous_step(
                sample, v_ref, sigmas, step, noise_level=args.noise_level, prev_sample=x_prev
            )
            _, logp_cand, mean_cand, _, _ = tr.h3_sample_previous_step(
                sample, v_cand, sigmas, step, noise_level=args.noise_level, prev_sample=x_prev
            )
            std_value = float(std.reshape(-1)[0])
            gap = (mean_ref - mean_cand).double()
            kl_sum = None if std_value == 0.0 else float((gap**2).sum() / (2 * std_value**2))
            kl_mean = None if kl_sum is None else kl_sum / gap.numel()
            reference_scale = float(v_ref.double().norm())
            entry[stream] = {
                "sigma": grid[step],
                "sigma_prev": grid[step + 1],
                "std": std_value,
                "log_prob_reference": float(logp_ref.reshape(-1)[0]),
                "log_prob_candidate": float(logp_cand.reshape(-1)[0]),
                "log_prob_delta": float((logp_cand - logp_ref).reshape(-1)[0]),
                "kl_nats_per_sample": kl_sum,
                "kl_nats_per_element": kl_mean,
                "mean_abs_gap_max": float(gap.abs().max()),
                "velocity_rel_l2": (
                    None
                    if reference_scale == 0.0
                    else float((v_cand - v_ref).double().norm() / reference_scale)
                ),
                "elements": gap.numel(),
            }
        result["steps"].append(entry)
        print(json.dumps(entry), flush=True)
    for stream in STREAMS:
        deltas = [abs(s[stream]["log_prob_delta"]) for s in result["steps"]]
        kls = [s[stream]["kl_nats_per_sample"] for s in result["steps"]]
        finite = [k for k in kls if k is not None]
        result[f"summary.{stream}"] = {
            "abs_log_prob_delta_max": max(deltas),
            "kl_nats_per_sample_max": max(finite) if finite else None,
            "kl_steps_defined": len(finite),
        }
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "steps"}))


if __name__ == "__main__":
    main()
