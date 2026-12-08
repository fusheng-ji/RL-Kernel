"""INK-32 / INK-40 softcap selected logprob and fused LM head prior art.

    python probe_logprob.py <out.json> <mode: default|vllm_bi> <part: logits|lmhead> [worktree]

logits: FP32 raw logits [T, 200058] (valid vocabulary of the 201024-row head), cap 30,
        targets in [0, 200058). Candidate logp of the target (softcap applied by the
        candidate if it can, else by torch before it) and d raw_logits.
lmhead: hidden [T, 2304] bf16, W [201024, 2304] bf16 (first 200058 rows valid), cap 30.
        Candidate logp and d hidden (row-local), dW run-to-run.
Sweep: probe row alone vs inside 25 batch sizes (1..4096) at front/middle/back, 3 seeds.
"""

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT, MODE, PART = sys.argv[1], sys.argv[2], sys.argv[3]
WT = sys.argv[4] if len(sys.argv) > 4 else None
if WT:
    sys.path.insert(0, WT)
MILES = os.environ.get("MILES_SRC")
FA_SRC = os.environ.get("FA_SRC")

import torch  # noqa: E402

if MODE == "vllm_bi":
    from vllm.model_executor.determinism.batch_invariant import enable_batch_invariant_mode

    enable_batch_invariant_mode()

from bi_sweep import SIZES, Acc, compare_to, env_header, record, sweep  # noqa: E402

dev = "cuda"
N, H, VP, VV, CAP = 4096, 2304, 201024, 200058, 30.0


@__import__("functools").cache
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def softcap(x):
    return CAP * torch.tanh(x / CAP)


def make_logits(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(N, VV, device=dev, generator=g) * 4.0
    y = torch.randint(0, VV, (N,), device=dev, generator=g)
    x[torch.arange(N, device=dev)[::7], y[::7]] += 60.0  # some confident rows (logit far above cap)
    return {"x": x, "y": y}


def make_head(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    return {"h": torch.randn(N, H, device=dev, generator=g).bfloat16(),
            "y": torch.randint(0, VV, (N,), device=dev, generator=g),
            "w": (torch.randn(VP, H, device=dev, generator=g) * H ** -0.5 * 3).bfloat16()}


def logits_fp64(x, y):
    return torch_logp(softcap(x.double()), y)


def logits_contract(x, y):  # INK-32: selected_logprob(softcap_valid_logits(raw)) == fused kernel
    from rl_engine.models.inkling2.lm_head_logprob import softcap_selected_logprob

    return softcap_selected_logprob(x, y, validate=False)


def head_fp64(h, y, w):
    return torch_logp(softcap(h.double() @ w[:VV].double().t()), y)


def head_contract(h, y, w):  # INK-32 unfused contract: det-GEMM FP32 logits -> softcap -> logprob
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob

    return lm_head_logprob(h, w, y)


def run_logits(fn, backward=True):
    res = sweep(fn, make_logits, {"x": 0, "y": 0}, ["x"] if backward else [], [0], n=N, backward=backward)
    inp, rows, g = make_logits(0), torch.arange(512, device=dev), ["x"] if backward else []
    res["vs_fp64_T512"] = compare_to(fn, inp, {"x": 0, "y": 0}, g, [0], logits_fp64, rows=rows)
    if WT:
        res["vs_INK32_contract_T512"] = compare_to(fn, inp, {"x": 0, "y": 0}, g, [0], logits_contract, rows=rows)
    return res


def run_head(fn, backward=True):
    res = sweep(fn, make_head, {"h": 0, "y": 0}, ["h", "w"] if backward else [], [0], n=N, backward=backward)
    inp, rows, g = make_head(0), torch.arange(256, device=dev), ["h"] if backward else []
    res["vs_fp64_T256"] = compare_to(fn, inp, {"h": 0, "y": 0}, g, [0], head_fp64, rows=rows)
    if WT:
        res["vs_INK32_unfused_contract_T256"] = compare_to(fn, inp, {"h": 0, "y": 0}, g, [0], head_contract, rows=rows)
    return res


class Fp32OutMatmul(torch.autograd.Function):
    """Verbatim copy of Miles _Fp32OutMatmul (models/inkling2/model.py)."""

    @staticmethod
    def forward(ctx, x_TD, w_VD):
        ctx.save_for_backward(x_TD, w_VD)
        return torch.mm(x_TD, w_VD.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_TV):
        x_TD, w_VD = ctx.saved_tensors
        grad_TV = grad_TV.to(x_TD.dtype)
        grad_x = torch.mm(grad_TV, w_VD, out_dtype=torch.float32).to(x_TD.dtype)
        grad_w = torch.mm(grad_TV.t(), x_TD, out_dtype=torch.float32).to(w_VD.dtype)
        return grad_x, grad_w


def miles_fused():
    sys.path.insert(0, MILES)
    return load("miles_fused_log_probs",
                os.path.join(MILES, "miles/backends/training_utils/loss/hub/fused_log_probs.py"))


def torch_logp(capped, y):
    return torch.log_softmax(capped, dim=-1).gather(-1, y[:, None]).squeeze(-1)


results = {"env": env_header(), "mode": MODE, "part": PART,
           "shape": {"T": N, "H": H, "V_padded": VP, "V_valid": VV, "cap": CAP},
           "cublas_env": {k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")}}

if PART == "logits" and MODE == "default":
    record(results, "torch softcap + log_softmax + gather (golden)",
           lambda: run_logits(lambda x, y: torch_logp(softcap(x), y)))

    def liger(x, y):
        from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction

        # Liger writes the gradient into its input during forward; give it its own copy
        xin = x if x.requires_grad else x.clone()
        return -LigerCrossEntropyFunction.apply(xin, y, None, -100, 0.0, 0.0, "none", CAP)[0]

    record(results, "Liger cross_entropy(softcap=30, reduction=none)", lambda: run_logits(liger))

    def miles(x, y):
        m = miles_fused()
        lp, _ = m.fused_log_probs_and_entropy(softcap(x), torch.arange(x.shape[0], device=dev), y, tp_group=None)
        return lp

    record(results, "Miles fused_log_probs_and_entropy (torch softcap first)", lambda: run_logits(miles))

    def vllm_ls(x, y):
        from vllm.model_executor.determinism.batch_invariant import log_softmax

        return log_softmax(softcap(x), dim=-1).gather(-1, y[:, None]).squeeze(-1)

    record(results, "vLLM batch_invariant.log_softmax (fwd only)", lambda: run_logits(vllm_ls, backward=False))

    def sgl_ls(x, y):
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import log_softmax

        return log_softmax(softcap(x), dim=-1).gather(-1, y[:, None]).squeeze(-1)

    record(results, "SGLang batch_invariant_ops.log_softmax (fwd only)", lambda: run_logits(sgl_ls, backward=False))

    def te_ce(x, y):
        from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy

        return -parallel_cross_entropy(softcap(x)[None], y[None], 0.0, False, None)[0]

    record(results, "TransformerEngine parallel_cross_entropy (torch softcap first)", lambda: run_logits(te_ce))

    def fla_ce(x, y):
        from fla.modules.fused_cross_entropy import cross_entropy_loss

        return -cross_entropy_loss(x, y, logit_softcapping=CAP)[0]

    record(results, "FLA fused cross_entropy_loss(logit_softcapping=30)", lambda: run_logits(fla_ce))

    def fa_ce(x, y):
        fa = load("fa_ce", os.path.join(FA_SRC, "flash_attn/ops/triton/cross_entropy.py"))
        return -fa.cross_entropy_loss(softcap(x), y)[0]

    record(results, "flash-attn triton cross_entropy_loss (verl path, torch softcap first)", lambda: run_logits(fa_ce))

    def fi_softmax(x, y):
        import flashinfer

        p = flashinfer.sampling.softmax(softcap(x))
        return torch.log(p.gather(-1, y[:, None]).squeeze(-1))

    record(results, "FlashInfer sampling.softmax -> log p[target] (fwd only)", lambda: run_logits(fi_softmax, backward=False))

    if WT:
        sys.path.insert(0, WT)

        def ours(x, y):
            from rl_engine.models.inkling2.lm_head_logprob import softcap_selected_logprob

            return softcap_selected_logprob(x, y, validate=False)

        record(results, "rl-kernel softcap_selected_logprob (this PR, reference)", lambda: run_logits(ours))

if PART == "lmhead":
    def miles_chain(h, y, w):
        m = miles_fused()
        logits = softcap(Fp32OutMatmul.apply(h, w)[:, :VV])
        lp, _ = m.fused_log_probs_and_entropy(logits, torch.arange(h.shape[0], device=dev), y, tp_group=None)
        return lp

    record(results, f"[{MODE}] Miles chain: torch.mm(out fp32) -> softcap -> Miles fused_log_probs",
           lambda: run_head(miles_chain))

    def golden_chain(h, y, w):
        return torch_logp(softcap(Fp32OutMatmul.apply(h, w)[:, :VV]), y)

    record(results, f"[{MODE}] torch.mm(out fp32) -> softcap -> log_softmax gather",
           lambda: run_head(golden_chain))

    def bf16_logits_chain(h, y, w):  # vLLM compute_logits shape: bf16 lm_head GEMM, cap, log_softmax
        return torch_logp(softcap(torch.nn.functional.linear(h, w)[:, :VV].float()), y)

    record(results, f"[{MODE}] F.linear (bf16 logits) -> softcap -> log_softmax (vLLM compute_logits path, fwd)",
           lambda: run_head(bf16_logits_chain, backward=False))

    if True:  # every mode: the fused libraries' chunk GEMMs go through cuBLAS too
        def liger_flce(h, y, w):
            from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction

            return -LigerFusedLinearCrossEntropyFunction.apply(
                h, w[:VV], y, None, None, -100, 0.0, 0.0, "none", CAP, False, torch.float32)[0]

        record(results, f"[{MODE}] Liger FusedLinearCrossEntropy(softcap=30, none, accum fp32)", lambda: run_head(liger_flce))

        for feps in (None, "high"):
            def cce(h, y, w, feps=feps):
                sys.path.insert(0, os.environ["CCE_SRC"])
                from cut_cross_entropy import linear_cross_entropy

                return -linear_cross_entropy(h, w[:VV], y, softcap=CAP, reduction="none", filter_eps=feps, impl="cce")

            record(results, f"[{MODE}] Cut Cross-Entropy linear_cross_entropy(softcap=30, none, filter_eps={feps})",
                   lambda: run_head(cce))

        def fla_flce_rows():
            """FLA FLCE has no per-token output (reduction mean|sum): sweep d hidden rows of the sum."""
            from fla.modules.fused_linear_cross_entropy import fused_linear_cross_entropy_loss

            acc = Acc()
            rep = None
            for seed in (0, 1, 2):
                inp = make_head(seed)

                def go(rows):
                    h = inp["h"].index_select(0, rows).clone().requires_grad_(True)
                    w = inp["w"][:VV].clone().requires_grad_(True)
                    loss = fused_linear_cross_entropy_loss(h, inp["y"].index_select(0, rows), w,
                                                           logit_softcapping=CAP, reduction="sum")
                    loss.backward()
                    return h.grad, w.grad

                gen = torch.Generator().manual_seed(seed)
                for r in (N // 3, N - 1):
                    alone = go(torch.tensor([r], device=dev))[0]
                    for m in SIZES:
                        others = torch.randperm(N, generator=gen)
                        others = others[others != r][: m - 1]
                        for pos in sorted({0, (m - 1) // 2, m - 1}):
                            rows = torch.cat([others[:pos], torch.tensor([r]), others[pos:]]).to(dev)
                            acc.add(go(rows)[0][pos:pos + 1], alone, f"seed={seed} size={m} pos={pos} row={r}")
                if seed == 0:
                    allr = torch.arange(N, device=dev)
                    ref = go(allr)[1]
                    rep = f"{sum(int(torch.equal(ref, go(allr)[1])) for _ in range(3))}/3 bitwise dW repeats"
            return {"fwd": "no per-token output (reduction mean|sum only)", "rowgrad": acc.dump(),
                    "param_repeat": rep}

        record(results, f"[{MODE}] FLA fused_linear_cross_entropy_loss(logit_softcapping=30, sum)", fla_flce_rows)

        if WT:
            sys.path.insert(0, WT)

            def ours(h, y, w):
                from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

                return lm_head_logprob_tc(h, w, y, validate=False)

            record(results, f"[{MODE}] rl-kernel lm_head_logprob_tc (this PR, reference)", lambda: run_head(ours))

json.dump(results, open(OUT, "w"), indent=1, default=str)
print("DONE", flush=True)
