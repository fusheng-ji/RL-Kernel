# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#872 task 25 vLLM R3 handoff, H1: strict MoE layer row invariance at the Marco-Nano shape.

The strict router (fixed-chunk cuBLASLt) was qualified at H x E = 64x8, 2048x128 and 7168x256,
and the grouped expert GEMM at the Qwen3-30B-A3B expert shape. Marco-Nano-Instruct is
H1024 / E232 / top-8 / F384, a new shape for both. Rollout and training batch the same tokens
differently, so each token's output must not depend on the batch around it.

For each weight set (``random``, a seeded random layer at the checkpoint's shape, plus layers
0 and L-1 of ``--model``), ``--probe`` token rows are run through ``strict_moe_forward`` alone
and as the last rows of batches of every size in ``--batches`` (the other rows random). Per
batch size the report gives rows whose ``router_logits``, ``topk_ids``, ``gate_weights`` or
output ``hidden`` differ in any bit from the probe-alone run. ``pass`` = no row differs
anywhere.

Run under the router contract env (``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

BATCHES = (1, 2, 7, 16, 17, 64, 100, 256, 1000, 1023, 1024, 1025, 2048, 4096, 8192)


def load_layer(model: Path, layer: int, experts: int) -> tuple[torch.Tensor, ...]:
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.layers.{layer}.mlp"
    names = [f"{prefix}.gate.weight"] + [
        f"{prefix}.experts.{e}.{p}_proj.weight"
        for e in range(experts)
        for p in ("gate", "up", "down")
    ]
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted({index[n] for n in names}):
        with safe_open(str(model / shard), framework="pt") as handle:
            for n in names:
                if index[n] == shard:
                    tensors[n] = handle.get_tensor(n).to(torch.bfloat16)
    router = tensors[f"{prefix}.gate.weight"]
    w13 = torch.stack(
        [
            torch.cat(
                [
                    tensors[f"{prefix}.experts.{e}.gate_proj.weight"],
                    tensors[f"{prefix}.experts.{e}.up_proj.weight"],
                ]
            )
            for e in range(experts)
        ]
    )
    w2 = torch.stack([tensors[f"{prefix}.experts.{e}.down_proj.weight"] for e in range(experts)])
    return router, w13, w2


def check(weights: tuple[torch.Tensor, ...], spec: Any, args: argparse.Namespace) -> dict:
    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward

    router, w13, w2 = (w.cuda() for w in weights)
    hidden_size = router.shape[1]
    gen = torch.Generator(device="cuda").manual_seed(25)
    probe = (torch.randn(args.probe, hidden_size, device="cuda", generator=gen) * 0.5).bfloat16()
    alone = strict_moe_forward(probe, router, w13, w2, spec)
    fields = ("router_logits", "topk_ids", "gate_weights", "hidden")
    report: dict[str, Any] = {}
    for batch in args.batches:
        filler = max(batch - args.probe, 0)
        rows = (
            probe
            if filler == 0
            else torch.cat(
                [
                    (
                        torch.randn(filler, hidden_size, device="cuda", generator=gen) * 0.5
                    ).bfloat16(),
                    probe,
                ]
            )
        )
        out = strict_moe_forward(rows, router, w13, w2, spec)
        report[str(batch)] = {
            f: int(
                (
                    getattr(out, f)[-args.probe :].reshape(args.probe, -1)
                    != getattr(alone, f).reshape(args.probe, -1)
                )
                .any(-1)
                .sum()
            )
            for f in fields
        }
    report["max_diff_rows"] = max(max(v.values()) for k, v in report.items() if k.isdigit())
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", type=int, default=16)
    parser.add_argument(
        "--batches", type=lambda s: [int(x) for x in s.split(",")], default=list(BATCHES)
    )
    args = parser.parse_args()
    args.batches = [max(b, args.probe) for b in args.batches]

    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_provenance
    from rl_engine.contracts.moe_hybrid import RouterSpec

    config = json.loads((args.model / "config.json").read_text())
    experts, top_k = config["num_experts"], config["num_experts_per_tok"]
    hidden, ffn, layers = (
        config["hidden_size"],
        config["moe_intermediate_size"],
        config["num_hidden_layers"],
    )
    spec = RouterSpec(
        num_experts=experts, top_k=top_k, normalize_topk=bool(config["norm_topk_prob"])
    )
    torch.manual_seed(872)
    random_layer = (
        (torch.randn(experts, hidden) * 0.02).bfloat16(),
        (torch.randn(experts, 2 * ffn, hidden) * 0.02).bfloat16(),
        (torch.randn(experts, hidden, ffn) * 0.02).bfloat16(),
    )
    report: dict[str, Any] = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "shape": {"H": hidden, "E": experts, "K": top_k, "F": ffn},
        "provenance": strict_moe_provenance(),
        "weights": {"random": check(random_layer, spec, args)},
    }
    for layer in (0, layers - 1):
        report["weights"][f"layer{layer}"] = check(
            load_layer(args.model, layer, experts), spec, args
        )
    report["pass"] = all(v["max_diff_rows"] == 0 for v in report["weights"].values())
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"pass": report["pass"], "provenance": report["provenance"]}))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
