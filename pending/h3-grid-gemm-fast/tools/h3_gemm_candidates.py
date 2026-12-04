# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GEMM candidates for the H3 grid (RFC #420 ``cuda_perf_closeout``, step 3, PR B survey).

After the same-bytes changes the grid's GEMM time is the base projections (BF16 operands, FP32
output, the rows' fixed FP32-tile launch at ~260-350 TFLOP/s) and the LoRA products, which run
in FP32 ``ieee`` arithmetic at 2-9 TFLOP/s because their ``N`` (the LoRA rank, 64 or 3 x 64)
leaves most of the GPU idle. A faster GEMM may replace either only if, at the grid's shapes, it is:

* **repeatable**: the same bytes on every call;
* **row invariant**: a row's bytes do not depend on how many rows share the call or where the row
  sits in it (the actor's CP shard has 2,148 rows, a rollout 4,296, the canonical run all of them);
* **column-shard invariant**: a column's bytes do not depend on which other columns share the call
  (TP shards ``N``; the fused LoRA ``z`` computes Q's, K's and V's ``A`` in one call);
* **FP32 output**: the row-parallel K-unit partials and the LoRA ``z`` are summed / used in FP32;

and accurate (error against FP64) and fast. Every candidate runs at every site on one GPU; the
report records each check, the relative L2 error against an FP64 product, time and TFLOP/s.

Sites (TP4 x CP2 rank 0 of the G6 actor, and the TP4 rollout; hidden 5,376, attention inner 7,168,
FFN 14,336, LoRA rank 64; from the census of the train pass):

* ``base_col_fwd``: Q / K / V / gate / up shard, ``x (M, 5376) @ W (3584, 5376)^T``;
* ``base_row_unit``: one K-unit of O / down, ``x[:, u] (M, 1792) @ W[:, u]^T``, strided operands;
* ``base_col_dx_unit``: a column ``dX`` unit, ``dY[:, u] (M, 1792) @ W[u] (1792, 5376)``;
* ``lora_z_col``: ``x (M, 5376) @ [A_q; A_k; A_v]^T (192, 5376)`` (BF16 values);
* ``lora_z_row_unit``: ``x[:, u] (M, 1792) @ A[:, u]^T (64, 1792)``, strided;
* ``lora_dz``: ``dY (M, 5376) @ B (5376, 64)`` (BF16 values).

Candidates (each BF16 x BF16 -> FP32 unless noted):

* ``rows``: today's base launch (``fixed_fp32_gemm.gemm``, 64 x 64 x 32 tiles, tensor cores);
* ``ieee``: today's LoRA launch (``h3_projection.gemm_f32``, FP32 ``ieee`` arithmetic);
* ``own_bf16``: ``h3_projection``'s BF16 tensor-core launch (128 x 128 x 64), FP32 output;
* ``own_bf16_64``: the same kernel with 64 x 64 x 64 tiles (more programs for skinny ``N``);
* ``own_bf16_64_sk<S>``: ``own_bf16_64`` over ``S`` fixed, equal K-chunks, summed by the fixed
  balanced tree (``tree_add``): a deterministic split-K whose order does not depend on M or N;
* ``cublaslt``: ``torch.mm(..., out_dtype=torch.float32)`` (cuBLASLt heuristics, as is);
* ``quack``: quack's CuTe-DSL GEMM, ``tuned=False``, ``split_k=1``, FP32 output;
* ``quack_sk<S>``: quack's batched GEMM over ``S`` fixed K-chunks (one launch), ``tree_add``;
* ``vllm_bi``: vLLM's batch-invariant persistent Triton matmul (BF16 output only).

    python tools/validation/models/h3_gemm_candidates.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import statistics
import traceback
from pathlib import Path

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.shared.triton.gemm import h3_projection as g
from rl_engine.distributed.algorithms.hierarchical import tree_add

HIDDEN, INNER, FFN, RANK, TP = 5376, 7168, 14336, 64, 4
UNIT = FFN // 8  # 1792: a down K-unit (O's is 896)
TALLER = 1000  # extra rows of the taller call in the row-invariance check

CONFIG_64 = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=4)


# --- candidates: a (M, K), b (K, N), possibly strided views -> (M, N) ----------------------------


def _rows(a, b):
    return fx.gemm(a, b, out_dtype=torch.float32)


def _ieee(a, b):
    return g.gemm_f32(a, b)


def _own(config):
    def run(a, b):
        return g._launch(a, b, None, torch.float32, False, False, config, ieee=False)

    return run


def _split_k(inner, chunks):
    def run(a, b):
        k = a.shape[1]
        if k % chunks:
            raise ValueError(f"K={k} does not split into {chunks} equal chunks")
        w = k // chunks
        return tree_add(
            [inner(a[:, i * w : (i + 1) * w], b[i * w : (i + 1) * w]) for i in range(chunks)]
        )

    return run


def _cublaslt(a, b):
    return torch.mm(a, b, out_dtype=torch.float32)


def _quack(a, b):
    from quack.gemm_interface import gemm

    return gemm(a, b, out_dtype=torch.float32, tuned=False, split_k=1)


def _quack_split_k(chunks):
    """quack's batched GEMM with the K chunks as the batch (one launch, every chunk a whole
    K loop of its own), the chunk partials summed by the fixed tree: a deterministic split-K."""

    def run(a, b):
        from quack.gemm_interface import gemm

        k = a.shape[1]
        if k % chunks:
            raise ValueError(f"K={k} does not split into {chunks} equal chunks")
        w = k // chunks
        a3 = a.unflatten(1, (chunks, w)).transpose(0, 1)  # (S, M, w), strided view of a
        b3 = b.unflatten(0, (chunks, w))  # (S, w, N)
        parts = gemm(a3, b3, out_dtype=torch.float32, tuned=False, split_k=1)
        return tree_add(list(parts.unbind(0)))

    return run


def _vllm_bi(a, b):
    from vllm.model_executor.determinism.batch_invariant import matmul_persistent

    return matmul_persistent(a.contiguous(), b.contiguous())


CANDIDATES = {
    "rows": _rows,
    "ieee": _ieee,
    "own_bf16": _own(g.CONFIG_BF16),
    "own_bf16_64": _own(CONFIG_64),
    "own_bf16_64_sk4": _split_k(_own(CONFIG_64), 4),
    "own_bf16_64_sk8": _split_k(_own(CONFIG_64), 8),
    "own_bf16_64_sk16": _split_k(_own(CONFIG_64), 16),
    "cublaslt": _cublaslt,
    "quack": _quack,
    "quack_sk2": _quack_split_k(2),
    "quack_sk4": _quack_split_k(4),
    "quack_sk8": _quack_split_k(8),
    "vllm_bi": _vllm_bi,
}


# --- sites ----------------------------------------------------------------------------------------


def _bf(gen, *shape):
    return torch.randn(*shape, generator=gen, device="cuda").bfloat16()


def make_site(name: str, m: int, gen) -> dict:
    """``a`` (M, K) and ``b`` (K, N) as the grid passes them, plus the column-shard variant:
    ``b_full`` whose columns ``[c0, c0 + N)`` are ``b``. ``m`` here counts the taller call's rows
    too; ``measure`` takes the first rows as ``a`` (same strides)."""

    if name == "base_col_fwd":
        w_full = _bf(gen, TP * 3584, HIDDEN)  # the gate/up width of all TP ranks
        a = _bf(gen, m, HIDDEN)
        return dict(a=a, b=w_full[3584:7168].t(), b_full=w_full.t(), c0=3584)
    if name == "base_row_unit":
        x = _bf(gen, m, 2 * UNIT)  # a rank's down input holds two units at TP4
        w = _bf(gen, HIDDEN, 2 * UNIT)
        return dict(a=x[:, UNIT:], b=w[:, UNIT:].t(), b_full=None, c0=0)
    if name == "base_col_dx_unit":
        dy = _bf(gen, m, 3584)
        w = _bf(gen, 3584, HIDDEN)
        return dict(a=dy[:, UNIT:], b=w[UNIT:], b_full=None, c0=0)
    if name == "lora_z_col":
        a_all = _bf(gen, 3 * RANK, HIDDEN)
        x = _bf(gen, m, HIDDEN)
        # column check: K's A alone vs columns [64, 128) of the fused call
        return dict(a=x, b=a_all[RANK : 2 * RANK].t(), b_full=a_all.t(), c0=RANK)
    if name == "lora_z_row_unit":
        x = _bf(gen, m, 2 * UNIT)
        a = _bf(gen, RANK, 2 * UNIT)
        return dict(a=x[:, UNIT:], b=a[:, UNIT:].t(), b_full=None, c0=0)
    if name == "lora_dz":
        dy = _bf(gen, m, HIDDEN)
        b = _bf(gen, HIDDEN, RANK)
        return dict(a=dy, b=b, b_full=None, c0=0)
    raise KeyError(name)


SITES = (
    "base_col_fwd",
    "base_row_unit",
    "base_col_dx_unit",
    "lora_z_col",
    "lora_z_row_unit",
    "lora_dz",
)


# --- checks ---------------------------------------------------------------------------------------


def _same(x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        x.shape == y.shape
        and x.dtype == y.dtype
        and torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    )


def _timed(fn, repeats: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def measure(cand: str, site: str, m: int, repeats: int, seed: int) -> dict:
    fn = CANDIDATES[cand]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    s = make_site(site, m + TALLER, gen)
    tall, b = s["a"], s["b"]
    a = tall[:m]
    k, n = a.shape[1], b.shape[1]
    rec: dict = dict(candidate=cand, site=site, m=m, n=n, k=k)
    try:
        out = fn(a, b)
        torch.cuda.synchronize()
    except Exception as exc:  # a candidate that cannot run this site is reported, not fatal
        rec.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
        return rec
    rec["ok"] = True
    rec["out_dtype"] = str(out.dtype).replace("torch.", "")
    rec["fp32_out"] = out.dtype == torch.float32
    rec["repeat_bitwise"] = all(_same(out, fn(a, b)) for _ in range(3))

    # row invariance: sub-ranges of the rows, and the rows inside a taller call
    spans = [(0, 1), (7, 129), (m // 2, m - m // 2), (m - 300, 300), (1, m - 1)]
    rows_ok = []
    for start, length in spans:
        part = fn(a[start : start + length], b)
        rows_ok.append(_same(part, out[start : start + length]))
    rows_ok.append(_same(fn(tall, b)[:m], out))  # the same rows inside a taller call
    rec["row_invariant"] = all(rows_ok)
    rec["row_checks"] = rows_ok

    # column-shard invariance (the TP shard of the base, Q/K/V fused in the LoRA z)
    if s["b_full"] is not None:
        full = fn(a, s["b_full"])
        rec["column_invariant"] = _same(full[:, s["c0"] : s["c0"] + n], out)
    else:
        rec["column_invariant"] = None

    ref = (a.double() @ b.double()).float()
    rec["rel_l2_vs_fp64"] = float(((out.float() - ref).norm() / ref.norm()).item())
    ms = _timed(lambda: fn(a, b), repeats)
    rec["ms"] = round(ms, 4)
    rec["tflops"] = round(2.0 * m * n * k / (ms * 1e-3) / 1e12, 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", default="2148,4296", help="M values (actor CP shard, rollout)")
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False  # gone in 2.14
    records = []
    for m in (int(v) for v in args.rows.split(",")):
        for site in args.sites.split(","):
            for cand in args.candidates.split(","):
                try:
                    rec = measure(cand, site, m, args.repeats, args.seed)
                except Exception:
                    rec = dict(
                        candidate=cand,
                        site=site,
                        m=m,
                        ok=False,
                        error=traceback.format_exc()[-600:],
                    )
                records.append(rec)
                print(json.dumps(rec), flush=True)
    dev = torch.cuda.get_device_properties(0)
    report = dict(
        tool="h3_gemm_candidates",
        device=dev.name,
        capability=list(torch.cuda.get_device_capability(0)),
        torch=torch.__version__,
        records=records,
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
