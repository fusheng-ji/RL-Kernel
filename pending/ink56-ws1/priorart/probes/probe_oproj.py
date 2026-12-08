"""INK-17 O projection + residual prior art.

    python probe_oproj.py <out.json> <mode: default|vllm_bi|sglang_bi> [rl_kernel_worktree]

mode vllm_bi   calls vLLM's enable_batch_invariant_mode() first (what VLLM_BATCH_INVARIANT=1
               does): on SM100 it sets CUBLAS_WORKSPACE_CONFIG=:16:8, CUBLASLT_WORKSPACE_SIZE=1,
               prefers cuBLASLt and turns reduced-precision reductions off.
mode sglang_bi calls SGLang's batch_invariant_ops.enable_batch_invariant_mode() (aten::mm /
               addmm / mm.dtype overrides with a persistent Triton matmul).
Rows: T = 4096 tokens, attention [T, OPROJ_IN] bf16 (default 3072 = 24 heads x 128), residual
[T, 2304] bf16, W [2304, OPROJ_IN] bf16 (Inkling 2 Mini shapes; 1536 / 768 = TP2 / TP4 shards).
Sweep: probe row alone vs inside batches of 25 sizes (1..4096) at front/middle/back, 3 seeds;
row-local grads (d attention, d residual) bitwise; dW run-to-run (3 repeats at T = 4096).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT, MODE = sys.argv[1], sys.argv[2]
WT = sys.argv[3] if len(sys.argv) > 3 else None
if WT:
    sys.path.insert(0, WT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

if MODE == "vllm_bi":
    from vllm.model_executor.determinism.batch_invariant import enable_batch_invariant_mode

    enable_batch_invariant_mode()
elif MODE == "sglang_bi":
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import enable_batch_invariant_mode

    enable_batch_invariant_mode()

from bi_sweep import compare_to, env_header, record, sweep  # noqa: E402

dev = "cuda"
N = 4096
HI = int(os.environ.get("OPROJ_IN", "3072"))  # 24 heads x 128 (TP1); 1536 / 768 = TP2 / TP4 row shards
HO = int(os.environ.get("OPROJ_OUT", "2304"))  # hidden


def make(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    return {"a": torch.randn(N, HI, device=dev, generator=g).bfloat16(),
            "r": torch.randn(N, HO, device=dev, generator=g).bfloat16(),
            "w": (torch.randn(HO, HI, device=dev, generator=g) * HI ** -0.5).bfloat16()}


ROWS = {"a": 0, "r": 0}


def contract(a, r, w):  # INK-17 contract: det-GEMM (INK-09) FP32 projection + FP32 residual, one cast
    from rl_engine.models.inkling2.attention_residual import attention_o_residual_triton

    return attention_o_residual_triton(a, r, w)


def fp64(a, r, w):
    return (a.double() @ w.double().t() + r.double())


def run(fn, grads=("a", "r", "w"), backward=True):
    res = sweep(fn, make, ROWS, list(grads) if backward else [], [0], n=N, backward=backward)
    inp = make(0)
    rows = torch.arange(1024, device=dev)
    g = [k for k in grads if k != "w"] if backward else []
    res["vs_fp64_T1024"] = compare_to(fn, inp, ROWS, g, [0], fp64, rows=rows)
    if WT:
        res["vs_INK17_contract_T1024"] = compare_to(fn, inp, ROWS, g, [0], contract, rows=rows)
    return res


def addmm(a, r, w):  # cuBLAS(Lt) epilogue C = residual, beta = 1: one rounding of acc + r
    return torch.addmm(r, a, w.t())


def linear_plus(a, r, w):  # Miles-style: bf16 projection, then a bf16 add (two roundings)
    return F.linear(a, w) + r


def mm_fp32_plus(a, r, w):  # FP32 projection + FP32 residual add, one cast (INK-17 semantics)
    return (torch.mm(a, w.t(), out_dtype=torch.float32) + r.float()).to(a.dtype)


results = {"env": env_header(), "mode": MODE, "shape": {"T": N, "H_in": HI, "H_out": HO, "dtype": "bf16"},
           "cublas_env": {k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")}}
record(results, f"[{MODE}] torch.addmm(residual, attn, W.t())", lambda: run(addmm))
record(results, f"[{MODE}] F.linear(attn, W) + residual", lambda: run(linear_plus))
record(results, f"[{MODE}] torch.mm(out_dtype=fp32) + residual.float() -> bf16 (fwd)",
       lambda: run(mm_fp32_plus, backward=False))

if MODE == "default":
    def te_case():
        import transformer_engine.pytorch as te

        lin = te.Linear(HI, HO, bias=False, params_dtype=torch.bfloat16, device=dev)

        def fn(a, r, w):
            lin.weight.data.copy_(w.detach())
            lin.weight.grad = None
            out = lin(a) + r
            return out

        res = run(fn, grads=("a", "r"))
        # weight grad determinism through the module parameter
        inp = make(0)
        ref = None
        same = 0
        for i in range(4):
            lin.weight.data.copy_(inp["w"])
            lin.weight.grad = None
            a = inp["a"].clone().requires_grad_(True)
            (lin(a) + inp["r"]).backward(torch.ones(N, HO, device=dev, dtype=torch.bfloat16))
            g = lin.weight.grad.clone()
            if ref is None:
                ref = g
            else:
                same += int(torch.equal(ref, g))
        res["param_repeat"] = f"{same}/3 bitwise repeats of weight grad at {N} rows"
        return res

    record(results, "[default] TransformerEngine te.Linear + residual", te_case)

    for backend in ("cublaslt", "cudnn", "cutlass"):
        def fi_case(backend=backend):
            from flashinfer import mm_bf16

            def fn(a, r, w):
                return (mm_bf16(a, w.t(), out_dtype=torch.float32, backend=backend) + r.float()).to(a.dtype)

            return run(fn, backward=False)

        record(results, f"[default] FlashInfer mm_bf16(backend={backend}, out fp32) + residual (fwd)", fi_case)

    if WT:
        sys.path.insert(0, WT)

        def ours(a, r, w):
            from rl_engine.models.inkling2.attention_residual import attention_o_residual_triton

            return attention_o_residual_triton(a, r, w)

        record(results, "[default] rl-kernel attention_o_residual_triton (this PR, reference)", lambda: run(ours))

json.dump(results, open(OUT, "w"), indent=1, default=str)
print("DONE", flush=True)
