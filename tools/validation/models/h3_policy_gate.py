# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Step-0 ratio gate (G1) and versioned recompute (N1) on the full MiniMax-H3.

``--stage g1``: for each geometry and configuration (``CONFIGS``), roll out a batch of four
under the CPS SDE and recompute it as batches ``[0]``, ``[2, 1]`` and ``[3]``. The modules whose
output depends on the batch are listed per arm. Negative controls, on the configurations that
pass: one velocity element moved by one ulp or by a relative 1e-3, another head kernel on the
training side, and a head that falls back at one step.

``--stage n1``: asynchronous training on one GPU. Version 1 is the peft initialisation; each
later version is one policy-gradient step on recorded samples (autograd through the provider
arm). Weight syncs land in the middle of a generation. Every sample is then recomputed at its
own version with autograd on, and the refusals are exercised. Ratio and KL are reported by version
lag, with the numerical part (must be zero) apart from policy staleness; a control with unpinned
kernels must show up in the numerical part only. ``--stage n1-fresh`` repeats the
recompute in a new process from the saved records and snapshots.

Quality is out of scope: the latents are random packed fixtures, not prompts.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.contracts.trajectory import schema
from rl_engine.models.minimax_h3.transition import step_noise
from rl_engine.validation.trajectory import policy as pol
from rl_engine.validation.trajectory import staleness as st
from rl_engine.validation.trajectory import versioned as ver
from rl_engine.validation.trajectory.adapters.h3_live import checkpoint_identity, h3_sigma_grids
from rl_engine.validation.trajectory.adapters.h3_policy import (
    H3FlowPolicy,
    layout_dependence,
    make_lora,
)
from rl_engine.validation.trajectory.ratio_gate import ratio_gate

# (text, latent frames, latent H, latent W, audio latents) as in ``h3_cases``.
MINI = dict(
    num_text_tokens=4, num_latent_frames=1, latent_height=4, latent_width=4, num_audio_latents=2
)
TRAIN_BATCHES = [[0], [2, 1], [3]]
# Everything the provider's kernels compute in batches runs one sample at a time in the provider
# arm; the candidate arm keeps its batches (its blocks are RL-Kernel operators).
PINNED: dict[str, dict[str, Any]] = {
    "provider": dict(execution="provider", per_sample=("transformer_blocks", "norm_out")),
    "candidate": dict(execution="candidate"),
}
ARMS = tuple(PINNED)
CONFIGS: dict[str, dict[str, Any]] = {
    "provider/native": dict(execution="provider", head="provider", text="provider"),
    "provider/heads": dict(execution="provider", text="provider"),
    "provider/heads+text": dict(execution="provider"),
    "provider/heads+text+per_sample_blocks": PINNED["provider"],
    "candidate/native": dict(execution="candidate", head="provider", text="provider"),
    "candidate/heads": dict(execution="candidate", text="provider"),
    "candidate/text": dict(execution="candidate", head="provider"),
    "candidate/heads+text": PINNED["candidate"],
}


def layout_of(name: str) -> dict[str, torch.Tensor]:
    from rl_engine.validation.models.h3_cases import H3_BLOCK_LAYOUTS, h3_fl2va_layout

    return h3_fl2va_layout(**(MINI if name == "mini" else H3_BLOCK_LAYOUTS[name]), device="cuda")


def brief(report: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in report.items() if k not in ("differences", "f1_verdicts")}
    out["differences_head"] = report.get("differences", [])[:4]
    return out


def brief_recompute(report: dict[str, Any]) -> dict[str, Any]:
    out = dict(report)
    out["versions"] = {
        v: {"lag": e["lag"], "gate": brief(e["gate"])} for v, e in report["versions"].items()
    }
    return out


def brief_staleness(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if k != "transitions"}


def stage_g1(args, make) -> dict[str, Any]:
    window = pol.SDEWindow(steps=tuple(range(args.steps)))
    requests = [pol.Request(sample_id=i, seed=args.seed) for i in range(4)]
    out: dict[str, Any] = {"layout_dependence": {}, "configs": {}}
    for geometry in args.geometries.split(","):
        for arm in ARMS:
            policy = make(geometry, execution=arm, head="provider", text="provider")
            state = {
                s: torch.cat(
                    [
                        step_noise(r.seed, -1, r.sample_id, s, (1, *policy.latent_shape(s)))
                        for r in requests
                    ]
                )
                for s in policy.streams
            }
            for batch in (2, 3, 4):
                part = {s: x[:batch] for s, x in state.items()}
                found = layout_dependence(policy, 0, part, list(range(batch)))
                out["layout_dependence"][f"{geometry}/{arm}/batch{batch}"] = found
                print(geometry, arm, batch, json.dumps(found["layout_dependent"]), flush=True)
        for name, config in CONFIGS.items():
            key = f"{geometry}/{name}"
            started = time.perf_counter()
            policy = make(geometry, **config)
            kw = dict(profile_id=f"h3_{name}")
            records = pol.rollout(policy, requests, window, **kw)
            report = ratio_gate(policy, records, TRAIN_BATCHES, **kw)
            entry: dict[str, Any] = {"gate": brief(report)}
            entry["same_shape"] = brief(ratio_gate(policy, records, [[0, 1, 2, 3]], **kw))
            if report["verdict"] == "pass":
                step = args.fault_step
                controls = {
                    "perturbed_one_ulp": dict(perturb=(step, 0.0)),
                    "perturbed_1e-3": dict(perturb=(step, 1e-3)),
                    "other_head_kernel": dict(head="provider"),
                    "hidden_fallback": dict(fallback_step=step),
                }
                entry["negative_controls"] = {
                    control: brief(
                        ratio_gate(
                            make(geometry, **{**config, **fault}), records, TRAIN_BATCHES, **kw
                        )
                    )
                    for control, fault in controls.items()
                }
            entry["seconds"] = time.perf_counter() - started
            out["configs"][key] = entry
            print(key, report["verdict"], report["first_divergence"], flush=True)
            for control, result in entry.get("negative_controls", {}).items():
                kinds = sorted({c["kind"] for c in result["conditions"]})
                print("  ", control, result["verdict"], result["first_divergence"], kinds)
    return out


def policy_gradient_step(policy: H3FlowPolicy, records, lr: float) -> dict[str, torch.Tensor]:
    """One gradient step of ``-sum(advantage * ratio)`` over two SDE steps of the records.

    Each tensor moves by ``lr`` times its gradient divided by that gradient's RMS. The
    advantages are +1 and -1: this moves the weights as training does, it does not learn."""

    batch = pol.ForcedBatch(policy, records, grad=True)
    grids, window = policy.sigma_grids(), batch.window
    advantage = torch.tensor([1.0 - 2.0 * (i % 2) for i in range(len(records))]).cuda()
    for index in window.steps[:2]:
        state = {
            s: batch._stack(lambda t: schema.tensor_key(index - 1, "latent", t), s)
            for s in policy.streams
        }
        with torch.enable_grad():
            velocity = policy.velocity(index, state, batch.ids)
            loss = torch.zeros((), device="cuda")
            for s in policy.streams:
                stored = batch._stack(lambda t: schema.tensor_key(index, "latent", t), s).cuda()
                old = batch._stack(lambda t: schema.tensor_key(index, "log_prob", t), s).cuda()
                new = pol.log_prob_of(
                    state[s].cuda(), velocity[s], grids[s], index, window.level(index), stored
                )
                loss = loss - (advantage * torch.exp(new - old)).sum()
            loss.backward()
    updated = {}
    for name, p in policy.lora.items():
        value = p.detach().float()
        if p.grad is not None:
            g = p.grad.float()
            rms = g.square().mean().sqrt()
            if not torch.isfinite(rms):
                raise RuntimeError(f"non-finite gradient for {name}")
            if rms > 0:
                value = value - lr * g / rms
            p.grad = None
        updated[name] = value.to(p.dtype)
    return updated


def save_records(directory: Path, records) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for r in records:
        (directory / f"{r.sample_id}.json").write_text(json.dumps(r.artifact) + "\n")
        tensors = {k: v.contiguous() for k, v in r.tensors.items()}
        save_file(tensors, str(directory / f"{r.sample_id}.safetensors"))


def load_records(directory: Path) -> list[pol.Record]:
    paths = sorted(directory.glob("*.json"), key=lambda p: int(p.stem))
    return [
        pol.Record(json.loads(p.read_text()), load_file(str(p.with_suffix(".safetensors"))))
        for p in paths
    ]


def forge(record: pol.Record, **fields) -> pol.Record:
    artifact = copy.deepcopy(record.artifact)
    meta = artifact["metadata"]["policy"]
    meta.update(fields)
    for step in meta["steps"]:
        step.update(fields)
    return pol.Record(schema.seal_dict(artifact), record.tensors)


def stage_n1(args, make) -> dict[str, Any]:
    geometry = args.geometries.split(",")[0]
    trainer = make(geometry, **PINNED["provider"])
    base_sha = dg.json_sha256(trainer.base_model())
    num_blocks = len(trainer.model.transformer_blocks)
    first = make_lora(num_blocks, rank=args.lora_rank, seed=args.seed)
    window = pol.SDEWindow(steps=tuple(range(1, args.steps // 2 + 1)))
    out: dict[str, Any] = {"window": window.describe(), "lora_rank": args.lora_rank}

    for arm in ARMS:
        profile = f"h3_{arm}_lora"
        policy = make(geometry, **PINNED[arm])
        store = ver.LoraSnapshotStore(base_sha, max_staleness=2)
        store.publish(1, first, 2.0)
        engine = ver.VersionedEngine(policy, store)
        engine.sync(1)
        entry: dict[str, Any] = {"snapshot_bytes": store.get(1).nbytes()}
        out[arm] = entry

        def generate(first_id: int, n: int = 3, before_step=None) -> list[pol.Record]:
            requests = [pol.Request(first_id + i, args.seed + first_id) for i in range(n)]
            return engine.generate(requests, window, profile_id=profile, before_step=before_step)

        def update(records: list[pol.Record]) -> int:
            """One trainer step at the newest version, published as the next one."""
            trainer.install(store.get(store.latest))
            new = policy_gradient_step(trainer, records, args.lr)
            return store.publish(store.latest + 1, new, 2.0).version

        samples = {1: generate(0)}
        syncs: list[str] = []

        def land(step: int) -> None:  # the sync of version 2 lands inside this generation
            if step == args.fault_step:
                syncs.append(engine.sync(update(samples[1])))

        samples[1] += generate(3, before_step=land)
        entry["sync_mid_generation"] = {
            "at_step": args.fault_step,
            "result": syncs,
            "versions_recorded": [s["version"] for s in samples[1][3].policy["steps"]],
            "version_lag_recorded": [r.policy["version_lag"] for r in samples[1]],
            "installed_after": engine.policy.version,
        }
        samples[2] = generate(6)
        engine.sync(update(samples[2]))
        samples[3] = generate(9)
        everything = samples[1] + samples[2] + samples[3]
        entry["versions"] = {str(v): store.get(v).sha256 for v in store.versions()}
        save_records(args.output / f"records-{arm}", everything)
        store.save(args.output / f"store-{arm}")

        kw = dict(profile_id=profile)
        for name, options in {
            "recompute_single_autograd": dict(micro_batch=1, grad=True),
            "recompute_pairs": dict(micro_batch=2),
        }.items():
            report = ver.recompute(policy, everything, store, **options, **kw)
            entry[name] = brief_recompute(report)
            lags = {v: e["lag"] for v, e in report["versions"].items()}
            print(arm, name, report["verdict"], "lags", lags, flush=True)

        report = st.version_staleness(policy, everything, store, micro_batch=2, **kw)
        entry["staleness"] = report  # with the single transitions
        unpinned = make(geometry, **{**PINNED[arm], "head": "provider", "text": "provider"})
        unpinned.install(store.get(store.latest))
        mismatch = st.version_staleness(unpinned, everything, store, micro_batch=2, **kw)
        for name, rep in (("staleness", report), ("unpinned_kernels", mismatch)):
            print(arm, name, rep["verdict"], "same version zero", rep["same_version_zero"])
            for lag, e in rep["lags"].items():
                parts = {
                    p: {
                        "log_prob_difference_mean_abs": e[p]["log_prob_difference"]["mean_abs"],
                        "ratio": [e[p]["ratio"]["min"], e[p]["ratio"]["max"]],
                        "kl_mean": e[p]["kl"]["mean"],
                    }
                    for p in st.PARTS
                }
                differing = e["numerical_bitwise_differing"]
                print("   lag", lag, "differing", differing, json.dumps(parts), flush=True)

        controls: dict[str, Any] = {"unpinned_kernels": brief_staleness(mismatch)}
        entry["negative_controls"] = controls
        one = samples[1][:1]
        policy.install(store.get(3))
        controls["recorded_v1_scored_at_v3"] = brief(ratio_gate(policy, one, [[0]], **kw))
        controls["wrong_version"] = brief_recompute(
            ver.recompute(policy, [forge(one[0], version=2)], store, **kw)
        )
        sha = store.get(2).sha256
        forged = forge(one[0], version=2, weights_sha256=sha)
        controls["consistent_forgery"] = brief_recompute(
            ver.recompute(policy, [forged], store, **kw)
        )
        held = store.get(1).tensors["0/attn.to_q/A"]
        original = held.clone()
        held.view(-1)[0] += 1
        controls["tampered_lora"] = brief_recompute(ver.recompute(policy, one, store, **kw))
        held.copy_(original)

        def swap_in(step: int) -> None:
            if step == args.fault_step:
                engine.sync(3)

        engine.sync(2)
        engine.on_sync = "swap"
        mixed = generate(20, 1, before_step=swap_in)
        engine.on_sync = "pin"
        controls["mixed_version"] = brief_recompute(ver.recompute(policy, mixed, store, **kw))
        update(samples[3])  # version 4: version 1 leaves the window
        controls["stale"] = brief_recompute(ver.recompute(policy, one, store, **kw))
        for name, report in controls.items():
            reasons = [r["reason"] for r in report.get("refused", [])]
            print(arm, name, report["verdict"], reasons, flush=True)
    return out


def stage_n1_fresh(args, make) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ARMS:
        policy = make(args.geometries.split(",")[0], **PINNED[arm])
        store = ver.LoraSnapshotStore.load(args.output / f"store-{arm}")
        records = load_records(args.output / f"records-{arm}")
        report = ver.recompute(policy, records, store, profile_id=f"h3_{arm}_lora", micro_batch=2)
        out[arm] = brief_recompute(report)
        print(arm, "fresh process", report["verdict"], flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("g1", "n1", "n1-fresh"), required=True)
    parser.add_argument("--geometries", default="mini,tiny")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--fault-step", type=int, default=4)
    parser.add_argument("--seed", type=int, default=420539)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    from diffusers import MiniMaxH3Transformer3DModel

    from rl_engine.backends.extension import _C

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        MiniMaxH3Transformer3DModel.from_pretrained(
            str(args.checkpoint / "transformer"),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        .to("cuda")
        .eval()
        .requires_grad_(False)
    )
    identity = checkpoint_identity(args.checkpoint)
    grids = h3_sigma_grids(args.steps, {"video": 12.0, "audio": 3.0})
    layouts: dict[str, Any] = {}

    def make(geometry: str, **kw) -> H3FlowPolicy:
        layout = layouts.setdefault(geometry, layout_of(geometry))
        return H3FlowPolicy(model, layout, base_identity=identity, sigma_grids=grids, **kw)

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    stages = {"g1": stage_g1, "n1": stage_n1, "n1-fresh": stage_n1_fresh}
    result = {
        "stage": args.stage,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "extension": _C.__file__,
        "rows": {g: int(layout_of(g)["token_tags"].numel()) for g in args.geometries.split(",")},
        "steps": args.steps,
        "result": stages[args.stage](args, make),
    }
    result["seconds"] = time.perf_counter() - started
    result["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    path = args.output / f"{args.stage}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", path, "seconds", result["seconds"], "peak GiB", result["peak_memory_gib"])


if __name__ == "__main__":
    main()
