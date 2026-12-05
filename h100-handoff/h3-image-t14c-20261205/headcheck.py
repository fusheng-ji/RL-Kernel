"""T14c head check: the FP32 chunk merge in this torch build, on fixed inputs.

    python headcheck.py --out head-<build>.json

Runs the real chunk GEMM of ``_triton_chunked_gemm_fp32`` on inputs drawn on the CPU (the same
bytes in every build), then merges the same partials twice:

* ``merge``: the branch's merge (in order, compensated);
* ``merge_tl_sum``: a verbatim copy of the merge it replaces (``tl.sum`` over the padded chunks).

It records the SHA-256 of the partials, of both merges and of the projection wrapper's output.
Comparing two builds' files shows whether each merge gives the same bytes in both.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.gemm import det_gemm as dg
from rl_engine.backends.shared.triton.gemm import video_output_projection_fp32 as vp


@triton.jit
def merge_tl_sum_kernel(
    partial_ptr,
    output_ptr,
    ELEMENTS,
    CHUNKS: tl.constexpr,
    PADDED_CHUNKS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """The replaced merge, unchanged: sum [chunk, element] partials with tl.sum."""

    offsets = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    chunks = tl.arange(0, PADDED_CHUNKS)
    values = tl.load(
        partial_ptr + chunks[:, None] * ELEMENTS + offsets[None, :],
        mask=(chunks[:, None] < CHUNKS) & (offsets[None, :] < ELEMENTS),
        other=0.0,
    )
    total = tl.sum(values, axis=0)
    tl.store(output_ptr + offsets, total, mask=offsets < ELEMENTS)


def merge_tl_sum(partial: torch.Tensor) -> torch.Tensor:
    chunks = partial.shape[0]
    elements = partial[0].numel()
    out = torch.empty(partial.shape[1:], device=partial.device, dtype=torch.float32)
    merge_tl_sum_kernel[(triton.cdiv(elements, 64),)](
        partial,
        out,
        elements,
        CHUNKS=chunks,
        PADDED_CHUNKS=triton.next_power_of_2(chunks),
        BLOCK_C=64,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return out


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def case(m: int, k: int, n: int, seed: int, tile) -> dict:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn((m, k), generator=gen).cuda()
    b = (torch.randn((k, n), generator=gen) / k**0.5).cuda()
    captured = []
    original = dg._merge_fp32_chunks

    def capture(partial, **kwargs):
        captured.append(partial.clone())
        return original(partial, **kwargs)

    dg._merge_fp32_chunks = capture
    try:
        if tile is None:
            wrapper = vp.projection_gemm_fp32(a, b)
        else:
            wrapper = dg._triton_chunked_gemm_fp32(a, b, tile=tile)
    finally:
        dg._merge_fp32_chunks = original
    (partial,) = captured
    merged, old = dg._merge_fp32_chunks(partial), merge_tl_sum(partial)
    ref = a.double() @ b.double()
    scale = float(ref.abs().max())
    return {
        "shape": [m, k, n],
        "chunks": int(partial.shape[0]),
        "partial": sha(partial),
        "merge": sha(merged),
        "merge_tl_sum": sha(old),
        "wrapper": sha(wrapper),
        "wrapper_is_merge": bool(torch.equal(wrapper, merged)),
        "max_rel_err_merge": float((merged.double() - ref).abs().max()) / scale,
        "max_rel_err_merge_tl_sum": float((old.double() - ref).abs().max()) / scale,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    res = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "capability": list(torch.cuda.get_device_capability()),
        "gpu": torch.cuda.get_device_name(),
        # the PDD head's forward (K 5376 -> 96, the 128 x 32 tile),
        # and a ragged tail on the default tile
        "cases": {
            "head_forward": case(4096, 5376, 96, 0, None),
            "ragged_default_tile": case(333, 1000, 200, 1, (dg._BLOCK_M, dg._BLOCK_N, 4)),
        },
    }
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
