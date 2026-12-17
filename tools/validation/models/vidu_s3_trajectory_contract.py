# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared trajectory contract on the full Vidu S3 Avatar-Mini (live adapter, RFC #1015).

The released Avatar-Mini BF16 backbone (all 24 blocks; ``--layers N`` is a smoke arm that never
counts) runs the block-causal streaming sampler of the row 53 gate (9 body chunks after the head,
grid 3x4, prompt change at chunk 4, reference change at chunk 7, eviction) behind
``ViduS3MiniLiveAdapter``, and the run is checked with ``rl_engine.contracts.trajectory``. The
conditioning inputs are seeded random tensors: nothing here is about the text / audio / VAE front
ends or image quality.

For each arm (``golden``: reference attention; ``strict``: FA4 joint attention):

1. ``reference``: capture on the rollout path (no grad).
2. ``repeat``: second capture in the same process; strict comparison (L0).
3. ``replay_forced`` / ``replay_free``: the training path (grad on the gradient-probe weights,
   detached commits, Self-Replay attention), forced and free-running; strict class. This is the
   train/rollout check (E_align).
4. ``neg_perturb``: forced replay with one velocity element moved by one BF16 ulp at
   ``--perturb-step``; must fail at exactly that step.
5. ``neg_timesteps`` / ``neg_seed``: capture with a changed timestep or noise seed; must be an
   input mismatch.
6. ``rollout_equivalence``: every velocity, latent and noise draw equals the bytes the streaming
   rollout (``streaming.rollout``) itself records.

Across arms, ``strict`` vs ``golden`` is compared with tensor metrics (report-only).
``--check-against DIR`` re-captures each arm's reference in a fresh process and compares it with
the one saved in DIR.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from rl_engine.contracts.trajectory import comparison as cmp  # noqa: E402
from rl_engine.validation.trajectory import replay as rp  # noqa: E402
from rl_engine.validation.trajectory.adapters.vidu_s3_live import (  # noqa: E402
    ViduS3MiniLiveAdapter,
)

ARMS = ("golden", "strict")
SESSION = dict(chunks=9, grid=(3, 4), seed=11, prompt_changes=(4,), reference_changes=(7,))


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


def _identity(weights: Path, layers: int) -> dict:
    ckpt = weights / "avatar-mini" / "backbone" / "bf16"
    out: dict = {"name": "vidu_s3", "variant": "avatar-mini", "layers": layers}
    for name in ("config.json", "export_manifest.json"):
        path = ckpt / name
        if path.exists():
            out[name + ".sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _rollout_equivalence(fx, inputs, kernels, adapter, tensors) -> dict:
    """Velocity / latent bytes and noise digests against ``streaming.rollout``'s own ledger."""
    from rl_engine.models.vidu_s3 import streaming as S
    from rl_engine.validation.models.vidu_s3_trajectory import EntryKey, tensor_digest

    ro = S.rollout(fx, inputs, kernels=kernels, keep=True, record_layers=False)
    noise = {e.key.chunk: e.digest for e in ro.ledger.noise}  # the ledger keeps noise digests only
    mismatches = []
    for index in range(adapter.num_steps):
        chunk, step = adapter.chunk_step(index)
        for n in ("velocity", "latent"):
            want = ro.ledger.tensor(EntryKey(chunk, step, -1, "video", n))
            if want is None or not torch.equal(want.cpu(), tensors[f"{index}.{n}.video"].cpu()):
                mismatches.append(f"{index}.{n}.video")
        if step == adapter.evals and noise.get(chunk) != tensor_digest(
            tensors[f"{index}.draw.video"]
        ):
            mismatches.append(f"{index}.draw.video")
    return {
        "compared_steps": adapter.num_steps,
        "compared_noise_draws": len(noise),
        "mismatches": mismatches,
        "pass": not mismatches and len(noise) == inputs.num_chunks - 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="root with avatar-mini/backbone/bf16/"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", default="golden,strict")
    parser.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    parser.add_argument("--perturb-step", type=int, default=13)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()

    from benchmarks.vidu_s3.row53_full_mini_gate import mini_fixture
    from benchmarks.vidu_s3.streaming_replay_gate import kernels_for
    from rl_engine.models.vidu_s3 import streaming as S

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    fx = mini_fixture(args.weights, "cuda", args.layers)
    tfx = fx.trainable()
    layers = len(fx.layer_ids)
    identity = _identity(args.weights, layers)
    args.output.mkdir(parents=True, exist_ok=True)
    capability = torch.cuda.get_device_capability(0)
    result: dict = {
        "device": {"name": torch.cuda.get_device_name(0), "capability": list(capability)},
        "torch": torch.__version__,
        "layers_loaded": layers,
        "full_model": layers == fx.cfg.num_layers,
        "session": {k: list(v) if isinstance(v, tuple) else v for k, v in SESSION.items()},
        "load_seconds": time.perf_counter() - started,
        "arms": {},
        "not_run": [],
    }

    def make_inputs(seed: int = SESSION["seed"]):
        kw = {**SESSION, "seed": seed}
        return S.random_inputs(fx.cfg, device="cuda", **kw)

    inputs = make_inputs()

    def dispatch(arm: str) -> dict:
        out = {"arm": arm, "attention": "golden" if arm == "golden" else "fa4"}
        if arm == "strict":
            from rl_engine.models.vidu_s3.joint_attention import readback

            out.update({f"strict.{k}": str(v) for k, v in sorted(readback().items())})
        return out

    def adapter(arm: str, *, replay: bool = False, **kw) -> ViduS3MiniLiveAdapter:
        return ViduS3MiniLiveAdapter(
            fx,
            kw.pop("inputs", inputs),
            kernels_for(arm, fx.cfg, replay=replay),
            model_identity=identity,
            mode="replay" if replay else "rollout",
            train_fixture=tfx if replay else None,
            dispatch=dispatch(arm),
            **kw,
        )

    refs: dict = {}
    with S.deterministic_algorithms():
        for arm in args.arms.split(","):
            if arm not in ARMS:
                raise ValueError(f"unknown arm {arm}")
            entry: dict = {}
            try:
                a = adapter(arm)
            except Exception as exc:  # e.g. FA4 missing: report, keep the other arm
                result["not_run"].append(f"{arm}: {type(exc).__name__}: {exc}")
                continue
            prof = rp.build_profile(
                f"vidu_s3_mini_{arm}",
                strict=True,
                dispatch=a.declared_dispatch,
                extra={"dtype": "bfloat16"},
            )
            t0 = time.perf_counter()
            ref, ref_t = rp.capture(a, prof, num_steps=a.num_steps, label=f"{arm}-reference")
            entry["capture_seconds"] = time.perf_counter() - t0
            entry["num_steps"] = a.num_steps
            refs[arm] = (ref, ref_t)
            if args.check_against is not None:
                saved = json.loads((args.check_against / f"{arm}-reference.json").read_text())
                saved_t = load_file(str(args.check_against / f"{arm}-reference.safetensors"))
                rep = cmp.compare(saved, ref, reference_tensors=saved_t, candidate_tensors=ref_t)
                entry["fresh_process"] = {
                    "artifact_sha256_equal": saved["artifact_sha256"] == ref["artifact_sha256"],
                    **_short(rep),
                }
                result["arms"][arm] = entry
                print(arm, json.dumps(entry)[:800], flush=True)
                continue
            _save(args.output, f"{arm}-reference", ref, ref_t)
            rep, _ = rp.capture(adapter(arm), prof, num_steps=a.num_steps, label=f"{arm}-repeat")
            entry["repeat"] = _short(cmp.compare(ref, rep, reference_tensors=ref_t))
            for mode in ("forced", "free_running"):
                r = adapter(arm, replay=True)
                report, _, _ = rp.replay(
                    r, ref, ref_t, mode=mode, profile=prof, label=f"{arm}-{mode}"
                )
                entry[f"replay_{mode}"] = {**_short(report), "cache_rebuilds": r.rebuilds}
            n = adapter(arm, perturb_step=args.perturb_step)
            report, _, _ = rp.replay(n, ref, ref_t, mode="forced", profile=prof, label=f"{arm}-neg")
            entry["neg_perturb"] = _short(report)
            ts = tuple(fx.cfg.numerics.timesteps)
            bad_ts = (ts[0], ts[1], (ts[1] + ts[2]) / 2, *ts[3:])
            for name, kw in (
                ("neg_timesteps", {"timesteps": bad_ts}),
                ("neg_seed", {"inputs": make_inputs(SESSION["seed"] + 1)}),
            ):
                b = adapter(arm, **kw)
                other, _ = rp.capture(b, prof, num_steps=b.num_steps, label=f"{arm}-{name}")
                entry[name] = _short(cmp.compare(ref, other))
            entry["rollout_equivalence"] = _rollout_equivalence(
                fx, inputs, kernels_for(arm, fx.cfg, replay=False), a, ref_t
            )
            result["arms"][arm] = entry
            print(arm, json.dumps(entry)[:2000], flush=True)

    if args.check_against is None and {"golden", "strict"} <= set(refs):
        (g, g_t), (s, s_t) = refs["golden"], refs["strict"]
        result["strict_vs_golden"] = _short(
            cmp.compare(g, s, reference_tensors=g_t, candidate_tensors=s_t, mode="cross_arm")
        )
    result["seconds"] = time.perf_counter() - started
    result["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    name = "fresh-process.json" if args.check_against is not None else "report.json"
    (args.output / name).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
