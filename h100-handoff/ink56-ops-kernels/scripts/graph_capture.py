# SPDX-License-Identifier: Apache-2.0
"""K2: capture forward + backward of every strict op in one CUDA graph each.

For every benchmark case at 96 tokens: run forward + autograd.grad eagerly on
a side stream, capture the same call in a CUDA graph, replay it, and compare
every gradient with the eager result bit for bit.

    python graph_capture.py --out graph.json
"""

from __future__ import annotations

import argparse
import json

import torch

from benchmarks.benchmark_inkling2_strict_ops import _cases
from rl_engine.models.inkling2.attn_res_mix import block_attention_residual_multi_strict
from rl_engine.models.inkling2.message_gates import (
    GateWeights,
    blend_cross_pass_message_rmsnorm_strict,
)
from rl_engine.models.inkling2.norm_clip import inkling_rmsnorm_tree_strict


def _o3_cases(tokens: int):
    """INK-56 O3 fused paths, same tuple layout as the benchmark cases."""
    dev, bf16 = torch.device("cuda"), torch.bfloat16
    hidden = 2304

    def rnd(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, device=dev) * scale).to(dtype).requires_grad_(True)

    srcs = [rnd(tokens, hidden, dtype=bf16) for _ in range(5)]
    qs = [rnd(hidden) for _ in range(3)]
    ws = [rnd(hidden, scale=0.1) for _ in range(3)]

    def multi(*a):
        outs = block_attention_residual_multi_strict(
            a[:4], a[4], list(a[5:8]), rmsnorm=True, rmsnorm_weights=list(a[8:11])
        )
        return torch.stack(outs, dim=1)

    yield (
        "O3 attn_res.input x3 + rmsnorm",
        None,
        multi,
        None,
        (*srcs, *qs, *ws),
        torch.randn(tokens, 3, hidden, device=dev).to(bf16),
    )
    d, m = rnd(tokens, hidden), rnd(tokens, hidden)
    down = rnd(64, 2 * hidden, dtype=bf16, scale=0.02)
    gain, forget = rnd(hidden, 64, dtype=bf16, scale=0.1), rnd(hidden, 64, dtype=bf16, scale=0.1)
    yield (
        "O3 message_gate + rmsnorm",
        None,
        lambda a, b, c, e, f, w: blend_cross_pass_message_rmsnorm_strict(
            a, b, GateWeights(c, e, f), w
        ),
        None,
        (d, m, down, gain, forget, ws[0]),
        torch.randn(tokens, hidden, device=dev).to(bf16),
    )
    x = rnd(tokens, hidden, dtype=bf16)
    yield (
        "O3 rmsnorm_tree",
        None,
        lambda a, w: inkling_rmsnorm_tree_strict(a, w),
        None,
        (x, ws[1]),
        torch.randn(tokens, hidden, device=dev).to(bf16),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()
    torch.manual_seed(0)
    rows = []
    for name, _ref, strict, _native, inputs, grad in [
        *_cases(args.tokens),
        *_o3_cases(args.tokens),
    ]:
        leaves = [t for t in inputs if t.requires_grad]

        def run(strict=strict, inputs=inputs, leaves=leaves, grad=grad):
            out = strict(*inputs)
            return (out, *torch.autograd.grad(out, leaves, grad))

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            eager = [t.detach().clone() for t in run()]
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        row = {"op": name, "tokens": args.tokens}
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            graph.replay()
            torch.cuda.synchronize()
            row["captured"] = True
            row["replay_equal"] = all(
                torch.equal(a, b) for a, b in zip(captured, eager, strict=True)
            )
        except Exception as exc:  # report, do not hide
            row["captured"] = False
            row["replay_equal"] = False
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    ok = sum(r["captured"] and r["replay_equal"] for r in rows)
    print(f"graph capture fwd+bwd: {ok}/{len(rows)} captured and bitwise equal to eager")


if __name__ == "__main__":
    main()
