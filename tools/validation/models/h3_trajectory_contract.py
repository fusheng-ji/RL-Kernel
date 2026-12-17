# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared trajectory contract on the full MiniMax-H3 (live adapter).

For each execution arm (``provider``: the provider's kernels; ``candidate``: RL-Kernel
candidate ops; ``candidate_strict``: plus strict boundary rows, SM90 only) this runs a
multi-step Euler ODE over the H3 reference sigma grids and records it with
``rl_engine.contracts.trajectory``:

1. ``reference``: capture, request alone in the batch (``single``).
2. ``repeat``: second capture in the same process; strict comparison (L0).
3. ``batched_forced`` / ``batched_free``: replay with the request as row 1 of a batch of
   two (train/rollout layout control), forced and free-running, strict class.
4. ``neg_perturb``: forced replay with one velocity element moved by one FP32 ulp at
   ``--perturb-step``; must fail at exactly that step.
5. ``neg_grid``: capture with the audio grid at the video shift; must be rejected as an
   input mismatch.
6. ``legacy_digests``: the same tensors recorded by the H3 recorder
   (``rlkernel.h3.trajectory.v1``) and read back must give identical digests.

Across arms, ``candidate`` vs ``provider`` reference is compared with tensor metrics.

``--fp32-reference`` (needs about 135 GB of GPU memory) then reloads the model in FP32 and
measures E_quality, the error of each bf16 arm against a high-precision run of the same
model, separately from E_align above:

* ``free``: the FP32 trajectory against the arm's trajectory, step by step (path error);
* ``forced_local``: the FP32 model is fed the arm's own state at every step, so each
  step's velocity difference is that step's local error.
``--check-against DIR`` instead re-captures each arm's reference in a fresh process and
compares it with the one saved in DIR (artifact hash and strict verdict).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import schema
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.adapters.h3 import from_h3
from rl_engine.validation.trajectory.adapters.h3_live import (
    H3LiveAdapter,
    checkpoint_identity,
    h3_sigma_grids,
)

ARMS = {
    "provider": dict(execution="provider", strict_boundaries=False),
    "candidate": dict(execution="candidate", strict_boundaries=False),
    "candidate_strict": dict(execution="candidate", strict_boundaries=True),
}


def _short(report: dict) -> dict:
    keys = ("verdict", "class", "mode", "reasons", "first_divergence", "summary", "not_run")
    out = {k: report.get(k) for k in keys}
    if out["first_divergence"]:
        out["first_divergence"] = {
            k: v
            for k, v in out["first_divergence"].items()
            if k in ("step", "boundary", "stream", "max_abs", "rel_l2", "missing_in")
        }
    return out


def _save(out: Path, name: str, artifact: dict, tensors: dict) -> None:
    (out / f"{name}.json").write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / f"{name}.safetensors"))


def _legacy_digest_check(artifact: dict, tensors: dict, label: str) -> dict:
    from rl_engine.models.minimax_h3 import trajectory as tj

    rec = tj.TrajectoryRecorder(
        variant="FL2VA",
        label=label,
        seed=0,
        sigma_grids={s: [float.fromhex(v) for v in g] for s, g in artifact["sigma_grids"].items()},
        initial_noise={s: tensors[schema.tensor_key(-1, "latent", s)] for s in ("video", "audio")},
    )
    for i in range(artifact["num_steps"]):
        rec.record_step(
            i,
            velocity={s: tensors[schema.tensor_key(i, "velocity", s)] for s in ("video", "audio")},
            latent={s: tensors[schema.tensor_key(i, "latent", s)] for s in ("video", "audio")},
        )
    converted = from_h3(rec.seal())
    same = [a["digests"] for a in artifact["step_records"]] == [
        b["digests"] for b in converted["step_records"]
    ]
    return {
        "digests_identical": same,
        "initial_identical": converted["initial_state"] == artifact["initial_state"],
        "sigma_grids_identical": converted["sigma_grids"] == artifact["sigma_grids"],
    }


def _quality(report: dict) -> dict:
    """Per-boundary relative-L2 series of a comparison report, summarised."""

    out: dict = {"reasons": report["reasons"][:2]}
    if not report["steps"]:
        return out
    for boundary in ("velocity", "latent"):
        for stream in ("video", "audio"):
            series = [
                step["boundaries"][boundary][stream].get("rel_l2") for step in report["steps"]
            ]
            values = [v for v in series if v is not None]
            out[f"{boundary}.{stream}.rel_l2"] = {
                "step0": series[0],
                "last": series[-1],
                "max": max(values) if values else None,
                "mean": sum(values) / len(values) if values else None,
            }
    return out


def _fp32_quality(model32, base, noise, identity, grids, args, refs) -> dict:
    """E_quality of each bf16 arm against the FP32 provider (see the module docstring)."""

    fa = H3LiveAdapter(
        model32,
        base,
        noise,
        model_identity=identity,
        sigma_grids=grids,
        execution="provider",
        input_dtype=torch.float32,
    )
    fprof = rp.build_profile(
        "h3_provider_fp32", strict=True, dispatch=fa.declared_dispatch, extra={"dtype": "float32"}
    )
    t0 = time.perf_counter()
    fref, fref_t = rp.capture(fa, fprof, num_steps=args.steps, label="fp32-reference")
    out: dict = {"capture_seconds": time.perf_counter() - t0, "arms": {}}
    _save(args.output, "fp32-reference", fref, fref_t)
    for arm, (ref, ref_t) in refs.items():
        free = cmp.compare(
            fref, ref, reference_tensors=fref_t, candidate_tensors=ref_t, mode="e_quality_free"
        )
        forced, _, _ = rp.replay(
            fa, ref, ref_t, mode="forced", profile=fprof, label=f"fp32-on-{arm}"
        )
        out["arms"][arm] = {"free": _quality(free), "forced_local": _quality(forced)}
        (args.output / f"e-quality-{arm}.json").write_text(
            json.dumps({"free": free, "forced_local": forced}, indent=1) + "\n"
        )
        print("e_quality", arm, json.dumps(out["arms"][arm])[:1500], flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=420539)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--video-shift", type=float, default=12.0)
    parser.add_argument("--audio-shift", type=float, default=3.0)
    parser.add_argument("--perturb-step", type=int, default=10)
    parser.add_argument("--arms", default="provider,candidate")
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--fp32-reference", action="store_true")
    args = parser.parse_args()
    from diffusers import MiniMaxH3Transformer3DModel

    from tools.validation.models.h3_full_model import packed_inputs

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()

    def load(dtype: torch.dtype):
        return (
            MiniMaxH3Transformer3DModel.from_pretrained(
                str(args.checkpoint / "transformer"),
                torch_dtype=dtype,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .to("cuda")
            .eval()
        )

    model = load(torch.bfloat16)
    base = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in packed_inputs("cuda").items()}
    gen = torch.Generator().manual_seed(args.seed)
    noise = {
        "video": torch.randn(base["hidden_states"].shape, generator=gen).cuda(),
        "audio": torch.randn(base["audio_hidden_states"].shape, generator=gen).cuda(),
    }
    identity = {**checkpoint_identity(args.checkpoint), "seed": args.seed}
    grids = h3_sigma_grids(args.steps, {"video": args.video_shift, "audio": args.audio_shift})
    args.output.mkdir(parents=True, exist_ok=True)
    capability = torch.cuda.get_device_capability(0)
    result: dict = {
        "device": {"name": torch.cuda.get_device_name(0), "capability": list(capability)},
        "torch": torch.__version__,
        "steps": args.steps,
        "load_seconds": time.perf_counter() - started,
        "arms": {},
        "not_run": [],
    }

    def adapter(arm: str, **kw) -> H3LiveAdapter:
        return H3LiveAdapter(
            model,
            base,
            noise,
            model_identity=identity,
            sigma_grids=kw.pop("sigma_grids", grids),
            **ARMS[arm],
            **kw,
        )

    refs: dict = {}
    for arm in args.arms.split(","):
        if ARMS[arm]["strict_boundaries"] and capability != (9, 0):
            result["not_run"].append(f"{arm}: strict boundary rows are SM90-only")
            continue
        entry: dict = {}
        result["arms"][arm] = entry
        try:
            a = adapter(arm)
        except Exception as exc:  # report a binding failure, keep the other arms
            entry["error"] = f"{type(exc).__name__}: {exc}"
            continue
        profile = rp.build_profile(
            f"h3_{arm}_bf16", strict=True, dispatch=a.declared_dispatch, extra={"dtype": "bfloat16"}
        )
        t0 = time.perf_counter()
        ref, ref_t = rp.capture(a, profile, num_steps=args.steps, label=f"{arm}-single")
        entry["capture_seconds"] = time.perf_counter() - t0
        refs[arm] = (ref, ref_t)

        if args.check_against is not None:
            saved = json.loads((args.check_against / f"{arm}-reference.json").read_text())
            saved_t = load_file(str(args.check_against / f"{arm}-reference.safetensors"))
            entry["fresh_process"] = {
                "artifact_sha256_equal": saved["artifact_sha256"] == ref["artifact_sha256"],
                **_short(
                    cmp.compare(
                        saved,
                        ref,
                        reference_tensors=saved_t,
                        candidate_tensors=ref_t,
                        mode="fresh_process",
                    )
                ),
            }
            continue

        _save(args.output, f"{arm}-reference", ref, ref_t)
        entry["reference_artifact_sha256"] = ref["artifact_sha256"]
        rep, rep_t = rp.capture(adapter(arm), profile, num_steps=args.steps, label=f"{arm}-repeat")
        entry["repeat"] = _short(
            cmp.compare(ref, rep, reference_tensors=ref_t, candidate_tensors=rep_t, mode="repeat")
        )
        for mode in rp.MODES:
            report, cand, cand_t = rp.replay(
                adapter(arm, layout="batched"),
                ref,
                ref_t,
                mode=mode,
                profile=profile,
                label=f"{arm}-batched-{mode}",
            )
            entry[f"batched_{mode}"] = _short(report)
            _save(args.output, f"{arm}-batched-{mode}", cand, cand_t)
            (args.output / f"{arm}-batched-{mode}.report.json").write_text(
                json.dumps(report, indent=1) + "\n"
            )
        report, _, _ = rp.replay(
            adapter(arm, perturb_step=args.perturb_step),
            ref,
            ref_t,
            mode="forced",
            profile=profile,
            label=f"{arm}-perturbed",
        )
        entry["neg_perturb"] = _short(report)
        entry["neg_perturb"]["expected_step"] = args.perturb_step
        bad_grids = h3_sigma_grids(
            args.steps, {"video": args.video_shift, "audio": args.video_shift}
        )
        bad, _ = rp.capture(
            adapter(arm, sigma_grids=bad_grids),
            profile,
            num_steps=args.steps,
            label=f"{arm}-badgrid",
        )
        entry["neg_grid"] = _short(cmp.compare(ref, bad, mode="capture"))
        entry["legacy_digests"] = _legacy_digest_check(ref, ref_t, f"{arm}-legacy")
        print(arm, json.dumps({k: v for k, v in entry.items()}, default=str)[:2000], flush=True)

    if args.check_against is None and {"provider", "candidate"} <= set(refs):
        (p, p_t), (c, c_t) = refs["provider"], refs["candidate"]
        result["candidate_vs_provider"] = _short(
            cmp.compare(p, c, reference_tensors=p_t, candidate_tensors=c_t, mode="cross_arm")
        )
    if args.fp32_reference and args.check_against is None and refs:
        total = torch.cuda.get_device_properties(0).total_memory
        if total < 150 * 2**30:
            result["not_run"].append("fp32_reference: needs about 135 GB of GPU memory")
        else:
            del a, model  # the last arm's adapter still holds the bf16 model
            gc.collect()
            torch.cuda.empty_cache()
            left = torch.cuda.memory_allocated()
            if left > 4 * 2**30:
                raise RuntimeError(f"{left / 2**30:.1f} GiB still allocated before the FP32 load")
            result["e_quality"] = _fp32_quality(
                load(torch.float32), base, noise, identity, grids, args, refs
            )
    name = "fresh-process.json" if args.check_against is not None else "report.json"
    (args.output / name).write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps(result, default=str)[:4000])


if __name__ == "__main__":
    main()
