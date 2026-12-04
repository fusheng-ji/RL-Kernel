# SPDX-License-Identifier: Apache-2.0
"""Compile every Inkling 2 MoE kernel config the library uses on this GPU.

For each config: shared memory from Triton, registers and spill stores from
``ptxas -v`` on the generated PTX (same ptxas and arch Triton uses).  Writes
one JSON line per kernel and a final ``{"gate": ...}`` line.

Gate: every config the library launches on this architecture compiles
(ptxas rc 0) and fits the device's shared memory; on SM90 also 0 spill stores
(the reason the library uses 8 warps there).  The fused TMA gather is only
launched on SM100; on SM90 it is compiled once more to record the expected
ptxas refusal (not part of the gate).

``--target 90`` cross-compiles for sm_90a on another GPU (dry run only).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile

import torch
from triton.backends.nvidia.compiler import get_ptxas
from triton.tools.tensor_descriptor import TensorDescriptor

from rl_engine.backends.shared.triton.moe import inkling2_moe as k

DEV = torch.device("cuda", 0)
MAJOR, MINOR = torch.cuda.get_device_capability(0)
if "--target" in sys.argv:
    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver

    target = int(sys.argv[sys.argv.index("--target") + 1])
    MAJOR, MINOR = divmod(target, 10)
    driver.active.get_current_target = lambda: GPUTarget("cuda", target, 32)
    setattr(k, "_arch_major", lambda device_index: MAJOR)
ARCH = MAJOR * 10 + MINOR
SUFFIX = "a" if MAJOR >= 9 else ""
SMEM_LIMIT = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
SM100 = k._is_sm100(DEV)


def ptxas_info(ptx: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
    proc = subprocess.run(
        [
            get_ptxas(ARCH).path,
            "-v",
            "--gpu-name",
            f"sm_{ARCH}{SUFFIX}",
            f.name,
            "-o",
            f.name + ".o",
        ],
        capture_output=True,
        text=True,
    )
    regs = [int(v) for v in re.findall(r"Used (\d+) registers", proc.stderr)]
    spills = [int(v) for v in re.findall(r"(\d+) bytes spill stores", proc.stderr)]
    return {"ptxas_rc": proc.returncode, "regs": max(regs or [0]), "spill_stores": sum(spills)}


def compile_one(name: str, kernel, args, gate: bool, **kw) -> dict:
    row: dict = {"kernel": name, "in_gate": gate}
    try:
        compiled = kernel.warmup(*args, grid=(1,), **kw)
        row.update(ok=True, smem=compiled.metadata.shared, **ptxas_info(compiled.asm["ptx"]))
        row["fits_smem"] = row["smem"] <= SMEM_LIMIT
    except Exception as exc:  # the refusal itself is the result
        lines = [ln for ln in str(exc).splitlines() if "rror" in ln][:2]
        row.update(ok=False, error=f"{type(exc).__name__}: {lines}")
    print(json.dumps(row), flush=True)
    return row


def main() -> int:
    bf16 = torch.bfloat16
    rows = []
    x = torch.empty(256, 2304, device=DEV, dtype=bf16)
    w = torch.empty(4, 2304, 2304, device=DEV, dtype=bf16)
    y = torch.empty(256, 2304, device=DEV, dtype=bf16)
    sched = torch.zeros(3 * 8 + 1, device=DEV, dtype=torch.int32)
    row_idx = torch.zeros(256, device=DEV, dtype=torch.int32)
    warps = k._num_warps(DEV, k.GEMM_NUM_WARPS)
    common = dict(
        NUM_SMS=torch.cuda.get_device_properties(0).multi_processor_count,
        BLOCK_M=k.BLOCK_M,
        BLOCK_K=k.BLOCK_K,
        GROUP_M=k.GROUP_M,
        num_warps=warps,
        num_stages=k.GEMM_NUM_STAGES,
    )
    for b_nk in (True, False):
        for gather in (False, True):
            if gather and not b_nk:
                continue
            w_block = [1, k.BLOCK_N, k.BLOCK_K] if b_nk else [1, k.BLOCK_K, k.BLOCK_N]
            x_block = [1, k.BLOCK_K] if gather else [k.BLOCK_M, k.BLOCK_K]
            rows.append(
                compile_one(
                    f"grouped_gemm nk={b_nk} gather={gather} warps={warps}",
                    k._grouped_gemm_kernel,
                    (
                        *[TensorDescriptor.from_tensor(x, x_block)] * 3,
                        row_idx,
                        TensorDescriptor.from_tensor(w, w_block),
                        y,
                        sched,
                        8,
                        256,
                        2304,
                        2304,
                        y.stride(0),
                    ),
                    gate=not gather or SM100,
                    DENSE=False,
                    HAS_ROW_IDX=gather,
                    B_NK=b_nk,
                    SPLIT_A=False,
                    WARP_SPEC=SM100,
                    BLOCK_N=k.BLOCK_N,
                    **common,
                )
            )
    # narrow dense layers (sink N=24, controller N=64, FP32 N=128): BLOCK_N and
    # stages chosen from N
    for n_out, out_t in (
        (24, bf16),
        (64, bf16),
        (128, bf16),
        (128, torch.float32),
        (200058, torch.float32),
    ):
        bn = k._block_n(n_out, out_t == torch.float32)
        w_n = torch.empty(1, min(n_out, 256), 2304, device=DEV, dtype=bf16)
        # odd row stride: the unaligned-store epilogue is the largest
        y_n = torch.empty(256, min(n_out, 256) + 1, device=DEV, dtype=out_t)[:, :-1]
        stages = k._gemm_stages(bn, SM100, out_t == torch.float32)
        rows.append(
            compile_one(
                f"dense nk N={n_out} {str(out_t)[6:]} bn={bn} stages={stages}",
                k._grouped_gemm_kernel,
                (
                    *[TensorDescriptor.from_tensor(x, [k.BLOCK_M, k.BLOCK_K])] * 3,
                    y_n,
                    TensorDescriptor.from_tensor(w_n, [1, bn, k.BLOCK_K]),
                    y_n,
                    y_n,
                    0,
                    256,
                    n_out + 7,
                    2304,
                    y_n.stride(0),
                ),
                gate=True,
                DENSE=True,
                HAS_ROW_IDX=False,
                B_NK=True,
                SPLIT_A=False,
                WARP_SPEC=SM100,
                BLOCK_N=bn,
                **{**common, "num_stages": stages},
            )
        )
    # router: forward (dense nk, FP32 out) and dX (dense kn, FP32 hi/mid/lo split)
    gate_w = torch.empty(1, 128, 2304, device=DEV, dtype=bf16)
    logits = torch.empty(256, 128, device=DEV, dtype=torch.float32)
    rows.append(
        compile_one(
            "router_fwd",
            k._grouped_gemm_kernel,
            (
                *[TensorDescriptor.from_tensor(x, [k.BLOCK_M, k.BLOCK_K])] * 3,
                logits,
                TensorDescriptor.from_tensor(gate_w, [1, k.SPLIT_BLOCK_N, k.BLOCK_K]),
                logits,
                logits,
                0,
                256,
                128,
                2304,
                logits.stride(0),
            ),
            gate=True,
            DENSE=True,
            HAS_ROW_IDX=False,
            B_NK=True,
            SPLIT_A=False,
            WARP_SPEC=SM100,
            BLOCK_N=k.SPLIT_BLOCK_N,
            **{**common, "num_stages": k._gemm_stages(k.SPLIT_BLOCK_N, SM100, True)},
        )
    )
    rows.append(
        compile_one(
            "router_dx_split",
            k._grouped_gemm_kernel,
            (
                *[TensorDescriptor.from_tensor(y[:, :128], [k.BLOCK_M, k.BLOCK_K])] * 3,
                y,
                TensorDescriptor.from_tensor(gate_w, [1, k.BLOCK_K, k.SPLIT_BLOCK_N]),
                y,
                y,
                0,
                256,
                2304,
                128,
                y.stride(0),
            ),
            gate=True,
            DENSE=True,
            HAS_ROW_IDX=False,
            B_NK=False,
            SPLIT_A=True,
            WARP_SPEC=SM100,
            BLOCK_N=k.SPLIT_BLOCK_N,
            **{**common, "num_stages": k.SPLIT_NUM_STAGES},
        )
    )
    # weight gradients: experts (BF16) and router (FP32 split)
    dw = torch.empty(4, 2304, 2304, device=DEV, dtype=bf16)
    offsets = torch.zeros(5, device=DEV, dtype=torch.int32)
    wg_warps = k._num_warps(DEV, k.WGRAD_NUM_WARPS)
    rows.append(
        compile_one(
            f"grouped_wgrad warps={wg_warps} (experts and hi/mid/lo row blocks)",
            k._grouped_wgrad_kernel,
            (
                TensorDescriptor.from_tensor(y, [k.WGRAD_BLOCK_R, k.WGRAD_BLOCK_N]),
                TensorDescriptor.from_tensor(x, [k.WGRAD_BLOCK_R, k.WGRAD_BLOCK_K]),
                dw,
                dw,
                offsets,
                256,
                128,
                2304,
                2304,
                dw.stride(0),
                dw.stride(1),
            ),
            gate=True,
            DENSE=False,
            HAS_ROW_IDX=False,
            BLOCK_N=k.WGRAD_BLOCK_N,
            BLOCK_K=k.WGRAD_BLOCK_K,
            BLOCK_R=k.WGRAD_BLOCK_R,
            num_warps=wg_warps,
            num_stages=k.WGRAD_NUM_STAGES,
        )
    )
    rows.append(
        compile_one(
            "split3 / split3_rowblocks",
            k._split3_rowblock_kernel,
            (logits, y, x, y, 256, 128, 2304, 128, 2304, 2304, 2304),
            gate=True,
            BLOCK_R=k.WGRAD_BLOCK_R,
            BLOCK=1024,
            K_BLOCK=1024,
            num_warps=4,
        )
    )
    rows.append(
        compile_one(
            "sum_chunks (router dW)",
            k._sum_chunks_kernel,
            (logits, logits, 4, 256 * 128),
            gate=True,
            BLOCK=k.ELEMWISE_BLOCK,
            num_warps=4,
        )
    )
    caps = (0.25, 4.0, 0.04, 25.0)
    rows.append(
        compile_one(
            "softcap_swiglu",
            k._softcap_swiglu_kernel,
            (y, y, 256, 1152, y.stride(0), y.stride(0), 1, 1152, *caps),
            gate=True,
            BLOCK=k.ELEMWISE_BLOCK,
            num_warps=4,
        )
    )
    rows.append(
        compile_one(
            "softcap_swiglu_backward",
            k._softcap_swiglu_backward_kernel,
            (y, y, y, 256, 1152, y.stride(0), y.stride(0), 1, 1152, *caps),
            gate=True,
            BLOCK=k.ELEMWISE_BLOCK,
            num_warps=4,
        )
    )
    gate_ok = all(
        r["ok"] and r["fits_smem"] and r["ptxas_rc"] == 0 and (SM100 or r["spill_stores"] == 0)
        for r in rows
        if r["in_gate"]
    )
    print(
        json.dumps(
            {
                "gate": gate_ok,
                "arch": f"sm_{ARCH}",
                "sm100_path": SM100,
                "smem_limit": SMEM_LIMIT,
                "contract": k.ARITHMETIC_CONTRACT,
            }
        )
    )
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
