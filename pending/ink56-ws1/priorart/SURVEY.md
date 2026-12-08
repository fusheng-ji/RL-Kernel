# INK-56 WS1 prior-art survey (Inkling 2 Mini strict rows) - measured batch invariance

Rule (#420 maintainer): survey existing libraries; measure batch invariance (BI); reuse if BI and the
semantics match; write our own only if non-BI, absent, or semantics/dtype/shape/hardware do not
match. Forward and backward judged separately. Speed is not a reason.

Round-2 logits results (with FP64 and contract comparisons, T = 512) are in `raw/logprob_logits.json`: every BI library logprob is within 1.9e-6 to 3.8e-6 of FP64, same order as ours, none bit-identical to the INK-32 contract. Round-2 O-proj K=1536 (TP2 shard): default cuBLAS addmm / F.linear BI.

**Status:** round 2 complete. Section 4b default-mode rows are confirmed by round 2 (`raw/lmhead_default.json`; Liger FLCE logp is 0.023 from FP64 because its logits are bf16, vs 3.8e-5 for ours). The vLLM-BI-mode LM-head rows come from round 1 (`raw/round1/lmhead_vllm_bi.json`): in round 2 the FP64 reference itself went through vLLM's `_log_softmax` override and failed to compile for float64 (harness artifact, not a library verdict). Round 1 and round 2 (real O-proj shapes 3072/1536/768, FP64 and contract comparisons, TE, fixed mamba/FLA decode harness, Megatron-style `weight[ids]`) are both complete. Round-1 raw outputs: `raw/round1/`.

## Setup

- GPU: 1x NVIDIA B200 (driver 580), torch 2.13.0+cu130, triton 3.7.1, Python 3.12.
- Libraries: liger-kernel 0.8.4, fla-core 0.5.2, vllm 0.30.0, sglang 0.5.21 (sglang-kernel 0.4.7),
  flashinfer-python 0.6.18.post1, transformer_engine 2.20.2, cut-cross-entropy 25.1.1 (wheel
  unpacked next to the probes, not installed), flash-attention source @94e22c9, Miles @1e1d3fe8
  (`miles/backends/torchtitan_utils/models/inkling2/layers.py`, `miles/kernels/softmax/token_log_softmax.py`),
  verl @1d367a4, Megatron-LM @52fbcbc, CUTLASS @0b55a2f, Vime @b9ecdf5.
- Reference column "rl-kernel (this PR)" runs our Triton kernels through the same harness, to show
  the probe separates BI from non-BI.
- Probes: `probes/` (`bi_sweep.py` harness; `probe_embedding.py`, `probe_conv.py`,
  `probe_oproj.py`, `probe_logprob.py`). Jobs: `jobs/*.sbatch`, env in `jobs/env.sh`.

### BI method

Row ops (O-proj, logprob, LM head): a probe row computed alone must have the same bits as the same
row inside batches of T in {1,2,3,7,8,9,63,64,65,127,128,129,255,256,257,1023,1024,1025,2047,2048,
3071,3072,3073,4095,4096} at the front, middle and back, 2 probe rows, 3 seeds (432 cases).
Row-local gradients (d input row) are compared the same way with a fixed upstream gradient.
Shared-parameter gradients (dW): bitwise over 3 repeated runs at T = 4096.
Embedding dW: probe ids occurring 1, 3 and 40 times in one block placed front/middle/back of
buffers of T in {44..8192} (20 sizes, straddling 3072), 3 seeds; dW[probe ids] must not change.
Short conv: one probe document (L in {1, 37, 300}) first/middle/last among random documents in
packed buffers of T in {64, 1024, 4096}, 3 seeds; output rows, dx rows, per-document state grad
and final state compared with the document alone; decode-1-after-36 and 20+17 chunked prefill
compared with the full prefill.

Reproduce (from `probes/`, after `source ../jobs/env.sh`):
`$PY probe_embedding.py out.json <rl-kernel>`, `$PY probe_conv.py out.json <rl-kernel>`,
`OPROJ_IN=3072 $PY probe_oproj.py out.json {default|vllm_bi|sglang_bi} <rl-kernel>`,
`$PY probe_logprob.py out.json {default|vllm_bi} {logits|lmhead} <rl-kernel>`.

## 1. INK-06 token embedding (V 201024 x H 2304, bf16)

| Library | Implementation | BI fwd | BI bwd (dW[probe ids], 180 cases; run-to-run) | Semantics match | Verdict |
|---|---|---|---|---|---|
| PyTorch | `F.embedding` / `embedding_dense_backward` (torch 2.13) | yes (rows == weight rows) | **no**: 126/180 differ, max abs 0.25; same with `use_deterministic_algorithms(True)`; run-to-run 3/3 | yes (gather) | fwd reusable (it is what we call); bwd not reusable: dW of an id depends on where its tokens sit and on T |
| Megatron-LM | `VocabParallelEmbedding` with `deterministic_mode=True` = `weight[ids]` (index backward) | yes | **yes**: 0/180 differ (default and deterministic algorithms); run-to-run 3/3 | gather yes; bits vs our ordered left fold not compared | **BI: reusable by the rule** (plain PyTorch indexing) |
| Liger | `ops/experimental/embedding.py` (`tl.atomic_add` backward) | yes | **no**: 180/180 differ, max abs 0.625; run-to-run 0/3 | yes | not reusable (atomics) |
| vLLM / SGLang | `VocabParallelEmbedding` / vLLM Inkling `embed_rmsnorm` (fused gather + norm) | gather only, inference | no backward | inference only | no backward |
| FLA, TE, FlashInfer, CCE, flash-attn, CUTLASS, verl, Vime | not found (grep for embedding kernels) | - | - | - | - |
| Miles | torchtitan `Embedding` = `nn.Embedding` | as PyTorch | as PyTorch | reference | - |
| rl-kernel (this PR) | `token_embedding_triton` | yes | yes: 0/180 differ; run-to-run 3/3 | - | ours: sorted-id FP32 left fold |

## 2. INK-10 short conv / INK-16 dynamic K/V conv (C 2304 static; C 1024, 8 heads dynamic; K 4, bf16)

Semantics required: Miles `ShortConv` bit for bit (residual tap, `(K+1)^-0.5` or `(2K+1)^-0.5` scale,
FP32 unfused mul+add, bf16-rounded static weight), packed varlen reset by positions/cu_seqlens,
state in/out with state gradients, decode == full, and (INK-16) per-token dynamic taps with grads.

| Library | Implementation | BI fwd (72 cases) | BI bwd | Semantics match | Verdict |
|---|---|---|---|---|---|
| Miles | `ShortConv` eager (reference) | yes | dx yes; dcoef yes; dW deterministic 3/3 | reference; no state / decode API | reference, training-only eager |
| FLA | `fla.modules.conv.causal_conv1d` (Triton), varlen + `initial_state` + `residual` | yes (out, final state) | dx yes, d initial_state yes; dW run-to-run 3/3 | no scale parameter, no dynamic taps; decode (initial_state and `causal_conv1d_update`) and 20+17 chunked 3/3 bitwise; closest emulation of Miles (weight bf16(s*w), residual bf16(s*x)) is not bitwise, max abs 0.0156 | BI but semantics do not match Miles (scale, dynamic K/V) |
| FLA | `backend="cuda"` | - | - | needs `causal_conv1d` package (not installed: "causal_conv1d_fn_cuda is not available") | not run |
| vLLM | Inkling `fused_sconv` (Triton, paged cache) | yes | no backward | residual unscaled, no scale, no dynamic taps; decode 3/3 and chunked 3/3 bitwise; emulation vs Miles not bitwise (max abs 0.0156) | inference only |
| SGLang | Inkling `causal_conv1d` (CUDA JIT extend) + Triton decode | yes | no backward | as vLLM; decode 3/3, chunked 3/3 bitwise | inference only |
| vLLM / SGLang | mamba `causal_conv1d_fn` / `_update` (Triton) | yes (out, final state; round 1 used cache line 0 = NULL_BLOCK_ID, fixed) | no backward | decode 3/3 bitwise; no residual, no scale, no dynamic taps | inference only |
| PyTorch | `F.conv1d(groups=C)` on padded [B, C, L] | yes (batch rows, L 64 and 1024) | dx yes, dW 3/3 | no varlen reset, no state, no residual/scale | not reusable (semantics) |
| Liger, TE, FlashInfer, CCE, flash-attn, CUTLASS, verl, Vime | not found (grep `causal_conv`/`short_conv`; CUTLASS has only conv2d/depthwise building blocks; FlashInfer only inside a fused KDA decode op) | - | - | - | - |
| rl-kernel (this PR) | `inkling_short_conv`, `inkling_dynamic_conv_with_coefficients` | yes | dx, dstate, dcoef yes; dW 3/3 | Miles bitwise (repo test) | ours |

## 3. INK-17 O projection + residual (attention [T, 3072] x W [2304, 3072] + residual [T, 2304], bf16 in, FP32 accumulate)

| Library | Implementation | BI fwd | BI bwd | Semantics match | Verdict |
|---|---|---|---|---|---|
| PyTorch / cuBLAS default | `torch.addmm(residual, a, W.t())` (residual in the epilogue) | **no** at K=3072 (TP1): 360/432 differ (T >= 9), max abs 0.031; BI at K=1536 and 768 | d a rows: BI at 3072/1536, **no** at K=768 (180/864, T >= 9); dW 3/3 | single rounding of acc + residual | not reusable (fwd non-BI at the real shape) |
| PyTorch / cuBLAS default | `F.linear` + residual; `mm(out_dtype=fp32)` + residual | **no**: T in {2,3,7,8} differ (max abs 0.0156) | d a rows yes | linear+add rounds twice | not reusable |
| vLLM | `VLLM_BATCH_INVARIANT` on SM100 = cuBLASLt, split-K off (`CUBLASLT_WORKSPACE_SIZE=1`), via torch.addmm | **yes** at K = 3072, 1536, 768 and 2304->2304 | **yes** (d a, d residual) at all K; dW 3/3 | addmm: single rounding (matches); bits differ from INK-09 det-GEMM | candidate; verdict depends on round 2 + whether INK-09 bits are required |
| SGLang | `batch_invariant_ops` persistent Triton matmul (aten::mm/addmm override) | `F.linear` + add and `mm(fp32)` + add: yes (3072->2304, round 1; round 2 hit a harness artifact: the FP64 check is routed through the override, KeyError float64) | yes; dW 3/3 | `addmm` with 2-D residual asserts ("bias is 1D"); composition double-rounds unless fp32 out | candidate (composition); bits differ from INK-09 |
| TransformerEngine | `te.Linear` + residual | **no** at K=3072: T in {2,3,7,8}; BI at 1536/768 | d a rows: **no** at K=768 | no fused residual | not reusable |
| FlashInfer | `mm_bf16(out fp32)` cublaslt / cudnn / cutlass | cublaslt, cudnn **no** (T 2-8); cutlass yes | no backward | 1-D bias only; residual added outside | fwd only (no backward) |
| Liger, FLA, CCE, flash-attn, verl, Vime | not found (no GEMM+residual op) | - | - | - | - |
| CUTLASS | epilogue `LinearCombination` with C = residual (template, no ready op) | not measured (BI depends on chosen tile / no split-K) | - | building block | - |
| rl-kernel (this PR) | `attention_o_residual_triton` (INK-09 det-GEMM tile + FP32 residual) | yes | yes; dW 3/3 | contract | ours |

## 4. INK-32 / INK-40 softcap selected logprob and fused LM head (V 201024 / 200058 valid, cap 30)

### 4a. From FP32 logits [T, 200058]

| Library | Implementation | BI fwd | BI bwd (d logits) | Semantics match | Verdict |
|---|---|---|---|---|---|
| PyTorch | `log_softmax(30 tanh(x/30)).gather` | **no**: 104/432 differ, max abs 2.4e-7 (T in {2,3,7,8,63,64,...,4096}) | **no**: 104/432 | yes | not reusable |
| Liger | `LigerCrossEntropyFunction(softcap=30, reduction="none")`, logp = -loss | yes | yes | softcap inside; ignore -100; FP32; not bitwise equal to the INK-32 contract (logp max abs 1.9e-6, dx 4.8e-7; FP64 error 1.9e-6, same as ours 3.8e-6) | **BI**, reusable at TP1 by the rule; no TP-vocab merge (INK-40) |
| FLA | `cross_entropy_loss(logit_softcapping=30)` | yes | yes | softcap inside; TP via process_group (all-gather LSE, TP-dependent bits) | **BI** (TP1); INK-40 TP invariance not provided |
| flash-attn (verl path) | `ops/triton/cross_entropy.py`, torch softcap first | yes | yes | needs a materialized capped copy | BI; softcap outside |
| Miles | `fused_log_probs_and_entropy` (row kernel), torch softcap first | yes | yes | needs capped copy; TP merge via NCCL all_reduce (not TP-invariant past 2 shards, per its docstring) | BI (TP1) |
| vLLM / SGLang | batch-invariant `log_softmax` | yes | no backward | inference | fwd only |
| FlashInfer | `sampling.softmax` -> log p | **no**: 252/432 | no backward | probabilities, not log-probs | not reusable |
| TransformerEngine | `parallel_cross_entropy`, torch softcap first | yes | yes | no softcap (needs capped copy); FP64 error 1.9e-6 | BI; softcap outside |
| rl-kernel (this PR) | `softcap_selected_logprob` | yes | yes | contract | ours |

### 4b. Fused LM head (hidden [T, 2304] bf16 @ W[201024, 2304] bf16 -> softcap -> logprob)

| Library | Implementation | BI fwd | BI bwd (d hidden rows; dW repeat) | Semantics match | Verdict |
|---|---|---|---|---|---|
| Liger | `LigerFusedLinearCrossEntropy(softcap=30, none, accum fp32)` | **no**: 258/432, max abs 2.3e-5 | **no**: 258/432; dW 3/3 | logits in bf16 (not FP32) | not reusable |
| Cut Cross-Entropy | `linear_cross_entropy(softcap=30, none, filter_eps=None / "high")` | **no**: 411/432 | **no**: 432/432; dW **0/3** run-to-run (lock/atomic merges) | softcap yes | not reusable |
| FLA | `fused_linear_cross_entropy_loss(logit_softcapping=30)` | no per-token output (mean/sum only) | **no**: 324/432; dW 3/3 | no per-token logprob | not reusable |
| Miles / PyTorch | `mm(out_dtype=fp32)` -> softcap -> Miles row kernel (materializes FP32 [T,V]) | default cuBLAS: yes | default cuBLAS: **no** (360/432, the K=V backward GEMM); with vLLM's split-K-off cuBLASLt setting: yes, dW 3/3 | materializes FP32 [T, V] logits | not a fused head; BI only with the process-wide cuBLASLt setting |
| vLLM | compute_logits (bf16 GEMM) + softcap + log_softmax | yes | inference | bf16 logits | not reusable |
| verl | `utils/kernel/linear_cross_entropy.py` | not measured (needs ray via `verl/__init__`) | | temperature only, no softcap | not reusable (semantics) |
| FlashInfer, TE, SGLang, CUTLASS, flash-attn, Vime | no fused LM-head logprob found (grep) | - | - | - | - |
| rl-kernel (this PR) | `lm_head_logprob_tc` | yes | yes; dW 3/3 | contract | ours |

> Published copy: the cluster job scripts (`jobs/*.sbatch`, `jobs/env.sh`) are not included. To rerun, use a venv with the library versions above, put CUDA libraries on `LD_LIBRARY_PATH`, and set `TRITON_F32_DEFAULT=ieee` where the setup says so. Paths in the raw tracebacks are redacted to `<venv>`, `<env>` and `<WORK>`.
