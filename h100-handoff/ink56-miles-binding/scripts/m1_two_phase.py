#!/usr/bin/env python3
"""M1 (b): Miles strict model vs strict forward_full on the real checkpoint, one model per process.

``miles``: build the Miles model through the RL-Kernel package in strict mode with the
trainer's dtypes (BF16, FP32 residual queries), loading the checkpoint shard by shard through
host memory, and save the strict selected logprobs of the packed samples. ``strict``: load
the framework-free strict model, run forward_full on the same tokens and compare bit for bit
(+0.0 vs -0.0 counts as a mismatch). No autograd (80 GB cards).
"""
import argparse
import json
import os
import time

import torch


def packs(path, samples, pack):
    data = torch.load(path, weights_only=False, map_location="cpu")["samples"][:samples]
    seqs = [torch.tensor(s["tokens"], dtype=torch.long) for s in data]
    for i in range(0, len(seqs), pack):
        group = seqs[i : i + pack]
        flat = torch.cat(group)
        positions = torch.cat([torch.arange(len(s)) for s in group])
        targets = torch.full_like(flat, -100)
        off = 0
        for s in group:
            targets[off : off + len(s) - 1] = s[1:]
            off += len(s)
        yield flat, positions, targets


def build_miles_strict(checkpoint, seq_len):
    from miles.utils.hf_utils.config import load_hf_config
    from safetensors import safe_open
    from torchtitan.config.parallelism import ParallelismConfig

    from rl_engine.integrations.orchestrators.miles.titan_models.inkling2 import build_model_config
    from rl_engine.validation.models.inkling2.miles_binding_check import _query_modules

    config = build_model_config(
        "looped",
        parallelism=ParallelismConfig(),
        seq_len=seq_len,
        hf_config=load_hf_config(checkpoint),
    )
    torch.set_default_dtype(torch.bfloat16)  # trainer dtypes without an FP32 copy of the model
    with torch.device("meta"):
        model = config.build()
    torch.set_default_dtype(torch.float32)
    for module in _query_modules(model):
        module.to(torch.float32)
    model.to_empty(device="cuda")
    model.init_states(buffer_device=torch.device("cuda"))
    adapter = type(model).state_dict_adapter_cls(config, checkpoint)
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    loaded = set()
    for name in files:
        with safe_open(os.path.join(checkpoint, name), framework="pt", device="cpu") as f:
            hf = {k: f.get_tensor(k) for k in f.keys() if adapter.from_hf_key(k) is not None}
        state = adapter.from_hf(hf)
        model.load_state_dict(state, strict=False)
        loaded.update(state)
    missing = [
        k for k in model.state_dict() if k not in loaded and not k.endswith("tokens_per_expert_E")
    ]
    if missing:
        raise RuntimeError(f"not loaded: {missing[:8]}")
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("miles", "strict"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokens-from")
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--pack", type=int, default=1)
    p.add_argument("--miles", help="strict phase: the miles phase output")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t0 = time.time()
    if a.phase == "miles":
        from rl_engine.integrations.orchestrators.miles.titan_models.inkling2 import (
            strict as binding,
        )
        from rl_engine.validation.models.inkling2.miles_binding_check import trainer_logprob

        calls = list(packs(a.tokens_from, a.samples, a.pack))
        model = build_miles_strict(a.checkpoint, max(len(c[0]) for c in calls))
        out = []
        with torch.no_grad():
            for flat, positions, targets in calls:
                lp = (
                    trainer_logprob(model, flat.cuda(), positions.cuda(), targets.cuda())
                    .float()
                    .cpu()
                )
                out.append(dict(tokens=flat, positions=positions, targets=targets, logprob=lp))
        record = {"calls": out, "ops": dict(binding.STRICT_OPS), "seconds": time.time() - t0}
        record["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        torch.save(record, a.out)
        print(
            json.dumps(
                {
                    "calls": len(out),
                    "ops_native": [
                        k for k, v in binding.STRICT_OPS.items() if v.startswith("native:")
                    ],
                }
            )
        )
        return
    from rl_engine.models.inkling2.strict import StrictInkling2Model, load_hf_weights

    saved = torch.load(a.miles, weights_only=False)
    model = StrictInkling2Model(load_hf_weights(a.checkpoint, device="cuda"))
    report = {
        "ops": saved["ops"],
        "miles_seconds": saved["seconds"],
        "miles_peak_gib": saved.get("peak_gib"),
        "calls": [],
    }
    with torch.no_grad():
        for call in saved["calls"]:
            want = (
                model.forward_full(
                    call["tokens"].cuda(), call["positions"].cuda(), targets=call["targets"].cuda()
                )
                .logprob.float()
                .cpu()
            )
            got = call["logprob"]
            report["calls"].append(
                {
                    "tokens": int((call["targets"] != -100).sum()),
                    "bit_mismatches": int((got.view(torch.int32) != want.view(torch.int32)).sum()),
                    "max_abs": float((got - want).abs().max()),
                    "nonfinite": int((~torch.isfinite(got)).sum()),
                }
            )
            print(json.dumps(report["calls"][-1]), flush=True)
    report["bit_mismatches"] = sum(c["bit_mismatches"] for c in report["calls"])
    report["strict_seconds"] = time.time() - t0
    report["strict_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"bit_mismatches": report["bit_mismatches"]}))


if __name__ == "__main__":
    main()
