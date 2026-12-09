"""Round 3, tier 0: the #907 review fix's eager fast path against the registered ops on H100.

For each strict op the vLLM rollout calls eagerly (RMSNorm, add + RMSNorm, packed FFN, packed FFN
into staging, canonical-column FFN, SM90 GEMM), at Qwen3-8B TP4 shapes and three batch sizes, with
plain weights and with vLLM ModelWeightParameter weights (registered as the vLLM integration does):

  - under torch.inference_mode() the guard admits the call (the fast path is taken);
  - the fast path's output is bitwise equal to torch.ops.rl_kernel.<op> with the same inputs, and to
    the wrapper outside inference mode (the registered-op path);
  - the staging op changes a normal output tensor's version counter, as the registered op does,
    so a tensor saved for backward and then written through the fast path still fails at
    backward. The exact count is not compared: through the dispatcher it depends on the torch
    version (torch <= 2.12 runs the op body below ADInplaceOrView, so the cuBLASLt `mm(out=)`
    inside does not count and the op bumps once; torch >= 2.13 counts it: two). The fast path
    bumps twice on both.

Prints one JSON object and exits 0 only if every row passes. Run in the fix tree on one H100.
usage: python rr_fastpath_sm90.py OUT_JSON
"""

from __future__ import annotations

import json
import os
import sys

import torch
from vllm.model_executor.parameter import ModelWeightParameter

import rl_engine.backends.cuda.ffn.ffn as cuda_ffn
import rl_engine.backends.cuda.gemm.det_gemm as det_gemm
from rl_engine.integrations.engines.rollout.vllm.runtime import (
    _allow_vllm_parameters_on_eager_fast_path,
)
from rl_engine.reference.norm import rms_norm
from rl_engine.utils import eager_dispatch

HIDDEN, INTER_PER_RANK, EPS = 4096, 3072, 1e-6  # Qwen3-8B, TP4
TOKENS = (1, 65, 1024)
OPS = torch.ops.rl_kernel
DEV = torch.device("cuda", 0)
BF16 = torch.bfloat16


def _weights(*shape, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    t = (torch.randn(*shape, generator=g, device=DEV, dtype=torch.float32) * 0.02).to(BF16)
    plain = torch.nn.Parameter(t, requires_grad=False)
    # As in the vLLM-parameter test: vLLM's __init__ needs a TP group; class and data count.
    vllm = torch.Tensor._make_subclass(ModelWeightParameter, t.clone(), False)
    return {"plain": plain, "vllm": vllm}


def _eq(a, b) -> bool:
    if isinstance(a, tuple):
        return all(_eq(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is torch.Tensor and type(b) is torch.Tensor and torch.equal(a, b)


def main() -> int:
    out_path = sys.argv[1]
    # det_gemm_linear's own fast path is on the SM90 backend; the staging FFN's direct-output GEMM
    # needs cuBLASLt (the backend AReaL's strict rollout selects). Both are set per case below.
    os.environ["RL_KERNEL_DET_GEMM_BACKEND"] = "sm90"
    report: dict = {
        "device": torch.cuda.get_device_name(DEV),
        "capability": list(torch.cuda.get_device_capability(DEV)),
        "vllm_registration": _allow_vllm_parameters_on_eager_fast_path(),
        "det_gemm_backend": det_gemm.det_gemm_backend(),
        "torch": torch.__version__,
        "rows": [],
    }
    norm_w = _weights(HIDDEN, seed=1)
    gate_up = _weights(2 * INTER_PER_RANK, HIDDEN, seed=2)
    down = _weights(HIDDEN, INTER_PER_RANK, seed=3)
    ok = report["vllm_registration"] is True and report["det_gemm_backend"] == "sm90"

    for tokens in TOKENS:
        g = torch.Generator(device=DEV).manual_seed(100 + tokens)
        x = torch.randn(tokens, HIDDEN, generator=g, device=DEV, dtype=torch.float32).to(BF16)
        res = torch.randn(tokens, HIDDEN, generator=g, device=DEV, dtype=torch.float32).to(BF16)
        for kind in ("plain", "vllm"):
            nw, gu, dn = norm_w[kind], gate_up[kind], down[kind]
            cases = {
                "strict_rms_norm": (
                    (x, nw),
                    lambda: rms_norm.strict_rms_norm(x, nw, eps=EPS),
                    lambda: OPS.strict_rms_norm(x, nw, EPS),
                ),
                "strict_add_rms_norm": (
                    (x, res, nw),
                    lambda: rms_norm.strict_add_rms_norm(x, res, nw, eps=EPS),
                    lambda: OPS.strict_add_rms_norm(x, res, nw, EPS),
                ),
                "qwen3_ffn_packed_inference": (
                    (x, gu, dn),
                    lambda: cuda_ffn._qwen3_ffn_packed_inference(x, gu, dn),
                    lambda: OPS.qwen3_ffn_packed_inference_cuda(x, gu, dn),
                ),
                "qwen3_ffn_canonical_columns": (
                    (x, gu, dn),
                    lambda: cuda_ffn._qwen3_ffn_canonical_columns(x, gu, dn, 4),
                    lambda: OPS.qwen3_ffn_canonical_columns_cuda(x, gu, dn, 4),
                ),
                "det_gemm_linear": (
                    (x, gu),
                    lambda: det_gemm.det_gemm_linear(x, gu),
                    lambda: OPS.det_gemm_fwd_weight(x, gu),
                ),
            }
            for name, (inputs, wrapper, op) in cases.items():
                row = {"op": name, "tokens": tokens, "weights": kind}
                try:
                    with torch.inference_mode():
                        row["fast_path"] = eager_dispatch.direct_call_allowed(*inputs)
                        fast = wrapper()
                        via_op = op()
                    with torch.no_grad():
                        op_path = wrapper()  # outside inference mode: the registered op runs
                    row["equal_op"] = _eq(fast, via_op)
                    row["equal_op_path"] = _eq(fast, op_path)
                    row["pass"] = bool(
                        row["fast_path"] and row["equal_op"] and row["equal_op_path"]
                    )
                except Exception as exc:  # report, do not hide
                    row.update(error=repr(exc), **{"pass": False})
                ok &= row["pass"]
                report["rows"].append(row)

            # Staging FFN: same bits; both paths change a normal output's version; the
            # saved-tensor check still fires.
            row = {"op": "qwen3_ffn_packed_inference_to_staging", "tokens": tokens, "weights": kind}
            os.environ["RL_KERNEL_DET_GEMM_BACKEND"] = "cublaslt_nosplitk"
            try:
                out_fast = torch.empty(tokens, HIDDEN, device=DEV, dtype=BF16)
                out_op = torch.empty_like(out_fast)
                v_fast, v_op = out_fast._version, out_op._version
                with torch.inference_mode():
                    row["fast_path"] = eager_dispatch.direct_call_allowed(x, gu, dn, out_fast)
                    cuda_ffn._qwen3_ffn_packed_inference_to_staging(x, gu, dn, out_fast)
                    OPS.qwen3_ffn_packed_inference_to_staging_cuda(x, gu, dn, out_op)
                row["version_delta"] = [out_fast._version - v_fast, out_op._version - v_op]
                row["equal_op"] = torch.equal(out_fast, out_op)
                # A tensor saved for backward, then written through the fast path.
                saved = torch.zeros(tokens, HIDDEN, device=DEV, dtype=BF16)
                scale = torch.ones((), device=DEV, dtype=BF16, requires_grad=True)
                loss = (scale * saved).sum()
                with torch.inference_mode():
                    cuda_ffn._qwen3_ffn_packed_inference_to_staging(x, gu, dn, saved)
                try:
                    loss.backward()
                    row["saved_tensor_check_raises"] = False
                except RuntimeError as exc:
                    row["saved_tensor_check_raises"] = "modified by an inplace operation" in str(
                        exc
                    )
                row["pass"] = bool(
                    row["fast_path"]
                    and row["equal_op"]
                    and min(row["version_delta"]) >= 1
                    and row["saved_tensor_check_raises"]
                )
            except Exception as exc:
                row.update(error=repr(exc), **{"pass": False})
            os.environ["RL_KERNEL_DET_GEMM_BACKEND"] = "sm90"
            ok &= row["pass"]
            report["rows"].append(row)

    report["ok"] = bool(ok)
    report["rows_passed"] = sum(r["pass"] for r in report["rows"])
    report["rows_total"] = len(report["rows"])
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1)
    print(
        f"fastpath-sm90 ok={report['ok']} rows {report['rows_passed']}/{report['rows_total']} "
        f"vllm_registration={report['vllm_registration']} backend={report['det_gemm_backend']}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
