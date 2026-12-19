# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Which H3 operation stops being batch-invariant at a realistic sequence length.

At the 12-row fixture the whole FP8 trajectory replays bitwise; at the repo's realistic
layouts the *unquantized* model's batched replay already diverges
(``docs/operators/fp8-dit-linear.md``). This probe asks each operation of an H3 block the
same question directly, without the model: run it on one sample alone, then on a batch of two
whose first row is that same sample, and compare row 0 **bitwise**.

Every op is called as the block calls it, at H3's own shapes (hidden 5376, 56 heads of 128,
FFN 14336/28672). An op that fails this is batch-dependent at that length; an op that passes
cannot be what breaks the trajectory.
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HIDDEN = 5376
HEADS = 56
HEAD_DIM = 128
FFN = 14336
SHAPES = {  # the block's linears, as (out, in)
    "attn.to_q": (HEADS * HEAD_DIM, HIDDEN),
    "attn.to_out.0": (HIDDEN, HEADS * HEAD_DIM),
    "ff.net.0.proj": (2 * FFN, HIDDEN),
    "ff.net.2": (HIDDEN, FFN),
}
BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "math": SDPBackend.MATH,
}


def _verdict(alone: torch.Tensor, batched: torch.Tensor) -> dict:
    row = batched[0]
    gap = (row.double() - alone[0].double()).abs()
    scale = alone[0].double().abs().max()
    return {
        "bitwise": torch.equal(alone[0], row),
        "max_abs": float(gap.max()),
        "rel_max": float(gap.max() / scale) if scale > 0 else 0.0,
        "elements_differing": int((gap > 0).sum()),
    }


def _attention(seq: int, dtype: torch.dtype, backend: str) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(11)
    shape = (2, HEADS, seq, HEAD_DIM)
    q, k, v = (torch.randn(shape, generator=gen, device="cuda", dtype=dtype) for _ in range(3))

    def run(inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if backend == "default":
            return F.scaled_dot_product_attention(*inputs)
        with sdpa_kernel([BACKENDS[backend]]):
            return F.scaled_dot_product_attention(*inputs)

    try:
        alone = run((q[:1], k[:1], v[:1]))
        batched = run((q, k, v))
    except RuntimeError as error:  # a backend this build refuses at this shape
        return {"error": str(error)[:160]}
    return _verdict(alone, batched)


def _linear(seq: int, dtype: torch.dtype, name: str, blas: str) -> dict:
    out_features, in_features = SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn((2, seq, in_features), generator=gen, device="cuda", dtype=dtype)
    w = torch.randn((out_features, in_features), generator=gen, device="cuda", dtype=dtype)
    previous = torch.backends.cuda.preferred_blas_library()
    if blas != "default":
        torch.backends.cuda.preferred_blas_library(blas)
    try:
        alone = F.linear(x[:1], w)
        batched = F.linear(x, w)
    finally:
        torch.backends.cuda.preferred_blas_library(previous)
    return _verdict(alone, batched)


def _fp8_linear(seq: int, name: str) -> dict:
    from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import Fp8DitLinear

    out_features, in_features = SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn((2, seq, in_features), generator=gen, device="cuda", dtype=torch.bfloat16)
    w = torch.randn((out_features, in_features), generator=gen, device="cuda", dtype=torch.bfloat16)
    op = Fp8DitLinear.from_dense(w)
    alone = op(x[:1].reshape(-1, in_features)).reshape(1, seq, out_features)
    batched = op(x.reshape(-1, in_features)).reshape(2, seq, out_features)
    return _verdict(alone, batched)


def _rows_sweep(name: str, dtype: torch.dtype, rows: list[int], blas: str) -> dict:
    """Row-subset invariance: the first ``m`` rows of a 2m-row call against an m-row call.

    This is the question a packed H3 request actually asks of a linear: the token refiner sees
    only the text rows, so a second sample in the batch doubles that count. ``m`` is small
    there (120 text rows in the ``medium`` layout), which is where cuBLAS starts splitting K.
    """

    out_features, in_features = SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn((2 * max(rows), in_features), generator=gen, device="cuda", dtype=dtype)
    w = torch.randn((out_features, in_features), generator=gen, device="cuda", dtype=dtype)
    previous = torch.backends.cuda.preferred_blas_library()
    if blas != "default":
        torch.backends.cuda.preferred_blas_library(blas)
    try:
        result = {}
        for m in rows:
            alone = F.linear(x[:m], w)
            doubled = F.linear(x[: 2 * m], w)[:m]
            gap = (doubled.double() - alone.double()).abs()
            result[m] = {
                "bitwise": torch.equal(alone, doubled),
                "max_abs": float(gap.max()),
                "elements_differing": int((gap > 0).sum()),
            }
    finally:
        torch.backends.cuda.preferred_blas_library(previous)
    return result


def _swiglu(gate: torch.Tensor) -> torch.Tensor:
    return F.silu(gate[..., :FFN]) * gate[..., FFN:]


def _norms(seq: int, dtype: torch.dtype) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(17)
    hidden = torch.randn((2, seq, HIDDEN), generator=gen, device="cuda", dtype=dtype)
    heads = torch.randn((2, HEADS, seq, HEAD_DIM), generator=gen, device="cuda", dtype=dtype)
    gate = torch.randn((2, seq, 2 * FFN), generator=gen, device="cuda", dtype=dtype)
    return {
        "rms_norm.hidden": _verdict(
            F.rms_norm(hidden[:1], (HIDDEN,)), F.rms_norm(hidden, (HIDDEN,))
        ),
        "rms_norm.qk": _verdict(F.rms_norm(heads[:1], (HEAD_DIM,)), F.rms_norm(heads, (HEAD_DIM,))),
        "swiglu": _verdict(_swiglu(gate[:1]), _swiglu(gate)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[12, 264, 925, 3160])
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--row-sweep",
        type=int,
        nargs="*",
        default=[4, 8, 16, 60, 120, 128, 240, 256, 512, 925, 2880],
        help="row counts m for the subset check: the first m rows of a 2m-row call",
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result: dict = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "dtype": args.dtype,
        "question": "row 0 of a batch of two, bitwise against the same sample run alone",
        "rows": {},
    }
    for seq in args.rows:
        entry: dict = {}
        for backend in ("default", *BACKENDS):
            entry[f"attention.{backend}"] = _attention(seq, dtype, backend)
        for name in SHAPES:
            entry[f"linear.{name}"] = _linear(seq, dtype, name, "default")
            entry[f"linear.{name}.cublaslt"] = _linear(seq, dtype, name, "cublaslt")
        entry["fp8_linear.attn.to_q"] = _fp8_linear(seq, "attn.to_q")
        entry.update(_norms(seq, dtype))
        failing = sorted(k for k, v in entry.items() if v.get("bitwise") is False)
        result["rows"][seq] = {"failing": failing, "ops": entry}
        print(json.dumps({"rows": seq, "failing": failing}), flush=True)
    if args.row_sweep:
        sweep: dict = {}
        for name in SHAPES:
            for blas in ("default", "cublaslt"):
                table = _rows_sweep(name, dtype, args.row_sweep, blas)
                sweep[f"{name}.{blas}"] = table
                broken = sorted(m for m, v in table.items() if not v["bitwise"])
                print(
                    json.dumps({"linear": name, "blas": blas, "not_row_invariant": broken}),
                    flush=True,
                )
        result["row_subset"] = sweep
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(result, handle, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
