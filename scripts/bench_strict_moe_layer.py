# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Cost of one strict MoE layer against the native paths (#872 task 25).

Arms, all on the same BF16 inputs (Qwen3-30B-A3B layer shape by default):

* ``strict``: ``strict_moe_forward`` (fixed-chunk FP32 router, reference route, grouped experts,
  reference combine). Needs the contract env; skipped with ``--skip-strict``.
* ``vllm``: vLLM's Triton ``fused_topk`` + ``fused_experts`` (the rollout's native path), forward
  only. Skipped, with the reason recorded, when vLLM is missing or its API differs.
* ``torch``: a plain reference (BF16 ``linear`` router, FP32 softmax, ``torch.topk``, renormalize,
  per-expert ``index_select`` loop, ``index_add_`` combine).

Forward ms per arm, forward+backward ms for ``strict`` and ``torch``, the forward split of the
strict layer (router / route / experts / combine), and a bits digest of each arm's output
(recorded, not compared: the arms are not meant to agree bitwise).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable


def _digest(t) -> str:  # type: ignore[no-untyped-def]
    import torch

    t = t.detach().contiguous().cpu()
    raw = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()[:16]


def _time_ms(fn: Callable[[], Any], warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


def _vllm_arm() -> tuple[Callable[..., Any] | None, str]:
    import importlib

    try:
        mod = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
        fused_experts = mod.fused_experts
        fused_topk = getattr(mod, "fused_topk", None)
        if fused_topk is None:  # vLLM >= 0.2x moved it into the router package
            router_mod = "vllm.model_executor.layers.fused_moe.router.fused_topk_router"
            fused_topk = importlib.import_module(router_mod).fused_topk
    except Exception as exc:  # noqa: BLE001 - record why the arm is absent
        return None, f"import: {exc!r}"[:300]

    def run(hidden, logits, w13, w2, top_k):  # type: ignore[no-untyped-def]
        topk = fused_topk(hidden, logits, top_k, True)
        weights, ids = topk[0], topk[1]
        return fused_experts(hidden, w13, w2, weights, ids)

    return run, "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--ffn", type=int, default=768)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens", default="1,64,1024,8192,32768")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--skip-strict", action="store_true")
    args = parser.parse_args(argv)

    import torch
    import torch.nn.functional as F

    from rl_engine.contracts.moe_hybrid import RouterSpec, reference_combine, reference_route

    torch.backends.cuda.matmul.allow_tf32 = False
    H, FF, E, K = args.hidden, args.ffn, args.experts, args.top_k
    spec = RouterSpec(num_experts=E, top_k=K)

    def randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return (torch.randn(*shape, generator=gen) * scale).bfloat16().cuda()

    router = randn(E, H, seed=1, scale=H**-0.5)
    w13 = randn(E, 2 * FF, H, seed=2, scale=H**-0.5)
    w2 = randn(E, H, FF, seed=3, scale=FF**-0.5)

    def torch_layer(x, r, a, b):  # type: ignore[no-untyped-def]
        logits = F.linear(x, r).float()
        probs = torch.softmax(logits, dim=-1)
        gates, ids = torch.topk(probs, K, dim=-1)
        gates = gates / gates.sum(dim=-1, keepdim=True)
        out = torch.zeros(x.shape[0], H, dtype=torch.float32, device=x.device)
        flat_ids, flat_gates = ids.flatten(), gates.flatten()
        rows = torch.arange(x.shape[0], device=x.device).repeat_interleave(K)
        for e in range(E):
            sel = (flat_ids == e).nonzero().squeeze(1)
            tok = rows.index_select(0, sel)
            h = F.linear(x.index_select(0, tok), a[e]).float()
            g, u = h.split(FF, dim=-1)
            y = F.linear((F.silu(g) * u).to(x.dtype), b[e]).float()
            out.index_add_(0, tok, y * flat_gates.index_select(0, sel).unsqueeze(1))
        return out.to(x.dtype)

    vllm_run, vllm_status = _vllm_arm()
    strict_status = "skipped (--skip-strict)"
    strict: Callable[..., Any] | None = None
    if not args.skip_strict:
        from rl_engine.backends.cuda.moe.strict_moe import (
            grouped_expert_mlp,
            strict_moe_forward,
            strict_moe_provenance,
            strict_router_logits,
        )

        strict, strict_status = strict_moe_forward, "ok"

    report: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "env": {
            k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")
        },
        "shape": {"hidden": H, "ffn": FF, "experts": E, "top_k": K},
        "arms": {"strict": strict_status, "vllm": vllm_status, "torch": "ok"},
        "provenance": None if strict is None else strict_moe_provenance(),
        "results": {},
    }
    try:
        import vllm

        report["vllm"] = vllm.__version__
    except Exception:  # noqa: BLE001
        report["vllm"] = None

    def strict_rows(row: dict[str, Any], x: torch.Tensor, dy: torch.Tensor, iters: int) -> None:
        fn = strict
        assert fn is not None
        with torch.no_grad():
            row["strict_fwd_ms"] = _time_ms(
                lambda: fn(x, router, w13, w2, spec), args.warmup, iters
            )
            row["strict_digest"] = _digest(fn(x, router, w13, w2, spec).hidden)
            logits32 = strict_router_logits(x, router)
            ids, gates = reference_route(logits32, spec)
            outs = grouped_expert_mlp(x, ids, w13, w2)
            row["strict_split_ms"] = {
                "router": _time_ms(lambda: strict_router_logits(x, router), args.warmup, iters),
                "route": _time_ms(lambda: reference_route(logits32, spec), args.warmup, iters),
                "experts": _time_ms(
                    lambda: grouped_expert_mlp(x, ids, w13, w2), args.warmup, iters
                ),
                "combine": _time_ms(
                    lambda: reference_combine(outs, gates, x.dtype), args.warmup, iters
                ),
            }
        params = [p.clone().requires_grad_(True) for p in (router, w13, w2)]
        xg = x.clone().requires_grad_(True)

        def fwd_bwd() -> None:
            fn(xg, params[0], params[1], params[2], spec).hidden.backward(dy)

        row["strict_fwd_bwd_ms"] = _time_ms(fwd_bwd, 2, max(3, iters // 2))

    for tokens in [int(t) for t in args.tokens.split(",")]:
        iters = max(3, args.iters if tokens <= 8192 else args.iters // 4)
        x = randn(tokens, H, seed=100 + tokens)
        dy = randn(tokens, H, seed=200 + tokens)
        row: dict[str, Any] = {}
        with torch.no_grad():
            row["torch_fwd_ms"] = _time_ms(
                lambda: torch_layer(x, router, w13, w2), args.warmup, iters
            )
            row["torch_digest"] = _digest(torch_layer(x, router, w13, w2))
            if vllm_run is not None:
                try:
                    logits = F.linear(x, router)
                    row["vllm_fwd_ms"] = _time_ms(
                        lambda: vllm_run(x, logits, w13, w2, K), args.warmup, iters
                    )
                    row["vllm_router_ms"] = _time_ms(
                        lambda: F.linear(x, router), args.warmup, iters
                    )
                    row["vllm_digest"] = _digest(vllm_run(x, logits, w13, w2, K))
                except Exception as exc:  # noqa: BLE001 - record, keep the other arms
                    row["vllm_error"] = repr(exc)[:300]
        params = [p.clone().requires_grad_(True) for p in (router, w13, w2)]
        xg = x.clone().requires_grad_(True)

        def bwd_torch() -> None:
            torch_layer(xg, *params).backward(dy)

        row["torch_fwd_bwd_ms"] = _time_ms(bwd_torch, 2, max(3, iters // 2))
        if strict is not None:
            try:
                strict_rows(row, x, dy, iters)
            except Exception as exc:  # noqa: BLE001 - e.g. the SM90 or contract-env refusal
                report["strict_error"] = repr(exc)[:300]
                strict = None
        report["results"][str(tokens)] = row
        print(
            json.dumps(
                {
                    "tokens": tokens,
                    **{k: v for k, v in row.items() if k.endswith("_ms")},
                }
            )
        )
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
