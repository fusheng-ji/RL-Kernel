# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The first module of the live H3 whose output changes when the request shares a batch.

``h3_batch_probe.py`` asks each operation in isolation and, at realistic lengths, every one of
them answers "bitwise equal". The model as a whole does not
(``docs/operators/fp8-dit-linear.md``), so the difference must come from how the forward calls
them. This probe runs one step of the live adapter twice -- the request alone, then the same
request as row 1 of a batch of two -- with a forward hook on every submodule, and digests the
request's own row of every output. The first module whose digest differs, in execution order,
is where the divergence enters; everything after it only carries it.

Digests, not tensors: 50 blocks of a realistic layout do not fit twice in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import torch
from torch import nn


def _digest(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().flatten().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layout-preset", default="medium")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--seed", type=int, default=420539)
    parser.add_argument("--output")
    args = parser.parse_args()

    from pathlib import Path

    from diffusers import MiniMaxH3Transformer3DModel

    from rl_engine.validation.trajectory.adapters.h3_live import H3LiveAdapter, h3_sigma_grids
    from tools.validation.models.h3_fp8_trajectory import sized_inputs

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        MiniMaxH3Transformer3DModel.from_pretrained(
            str(Path(args.checkpoint) / "transformer"),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        .to("cuda")
        .eval()
    )
    base = {
        k: (v.detach() if torch.is_tensor(v) else v)
        for k, v in sized_inputs(args.layout_preset, "cuda").items()
    }
    gen = torch.Generator().manual_seed(args.seed)
    noise = {
        "video": torch.randn(base["hidden_states"].shape, generator=gen).cuda(),
        "audio": torch.randn(base["audio_hidden_states"].shape, generator=gen).cuda(),
    }
    grids = h3_sigma_grids(args.step + 1, {"video": 12.0, "audio": 3.0})

    runs = {}
    for layout, batch, row in (("single", 1, 0), ("batched", 2, 1)):
        adapter = H3LiveAdapter(
            model,
            base,
            noise,
            model_identity={"name": "probe"},
            sigma_grids=grids,
            layout=layout,
        )
        seen: list[tuple[str, str, str]] = []
        handles = []

        def hook(name: str, bucket=seen, batch=batch, row=row):
            def inner(module: nn.Module, inputs, output):
                tensor = output[0] if isinstance(output, (tuple, list)) and output else output
                if not torch.is_tensor(tensor) or tensor.numel() == 0:
                    return
                if tensor.dim() >= 2 and tensor.shape[0] == batch:
                    tensor = tensor[row]
                bucket.append((name, type(module).__name__, _digest(tensor)))

            return inner

        for name, module in model.named_modules():
            if name:
                handles.append(module.register_forward_hook(hook(name)))
        try:
            adapter.step(0, adapter.initial_state(), {}, {})
        finally:
            for handle in handles:
                handle.remove()
        runs[layout] = seen
        print(json.dumps({"layout": layout, "modules": len(seen)}), flush=True)

    single, batched = runs["single"], runs["batched"]
    result: dict = {
        "layout_preset": args.layout_preset,
        "packed_rows": int(base["token_tags"].shape[-1]),
        "modules_single": len(single),
        "modules_batched": len(batched),
        "first_divergence": None,
        "divergences": [],
        "order_mismatch": None,
    }
    for index, (left, right) in enumerate(zip(single, batched)):
        if left[0] != right[0]:
            result["order_mismatch"] = {"index": index, "single": left[0], "batched": right[0]}
            break
        if left[2] != right[2]:
            entry = {"index": index, "module": left[0], "class": left[1]}
            if result["first_divergence"] is None:
                result["first_divergence"] = entry
            if len(result["divergences"]) < 24:
                result["divergences"].append(entry)
    print(json.dumps(result, indent=1))
    if args.output:
        with open(args.output, "w") as handle:
            json.dump({**result, "single": single[:400], "batched": batched[:400]}, handle)


if __name__ == "__main__":
    main()
