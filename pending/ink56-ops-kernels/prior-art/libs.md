# INK-56 Inkling 2 ops: library prior-art survey (source reading)

Date 2026-12-06. Read-only: source reading only, no runs, no installs.

**BI by construction** means: each output row is computed by one program (or a fixed set of programs) whose configuration depends only on the row width and flags, never on the row count; the reduction order is fixed; no atomics; no split-K / split-KV / autotune key that sees the batch. "Within a process" marks Triton autotune whose key excludes the batch but whose winner is chosen by timing. In that case the bits are batch-independent inside one process but can differ between processes unless the autotune cache is pinned.

Measured verdicts are reused from the 2026-10-08 #420 survey results (B200, torch 2.13, rounds R1 to R5, per-row standard) and cited as "measured Rn".

## Versions read

| Library | Version / commit | Notes |
|---|---|---|
| CUTLASS | `0b55a2f691` (2026-09-23) | |
| FlashAttention | `94e22c9066` (2026-10-06) | `flash_attn/ops/triton`, `flash_attn/cute` |
| FlashInfer | `34bb66e4d0` (2026-10-10) source; wheel 0.6.18.post1 | |
| vLLM | 0.30.0 wheel | C++/CUDA sources are not in the wheel, so `torch.ops._C` and `_moe_C` kernels are not inspected |
| SGLang | 0.5.21 wheel, plus source `99f0be5615` (2026-11-24, Python only) | generic kernels only |
| Miles | `05bd9cb2af` (2026-10-10) | generic `miles/kernels` only |
| verl | `1d367a4f45` | |
| Vime | `b9ecdf5d6b` (2026-08-28) | |
| Megatron-LM | `52fbcbc18c` (2026-10-08) | |
| Liger-Kernel | 0.8.4 | |
| Transformer Engine | 2.20.2 | C++ sources are not in the wheel |
| flash-linear-attention | fla-core 0.5.2 | |


## Process-wide BI modes: what they cover

| Mode | aten ops replaced | Notes |
|---|---|---|
| vLLM 0.30.0 `VLLM_BATCH_INVARIANT` (`model_executor/determinism/batch_invariant.py` L1055-1135) | `_log_softmax`, `softmax`, `_softmax`, `mean.dim`, `bmm`. On SM80/XPU only, also `mm`, `addmm`, `matmul`, `linear` (L1067-1074) | On SM90/SM100 the GEMM path only sets `CUBLAS_WORKSPACE_CONFIG=:16:8` and `CUBLASLT_WORKSPACE_SIZE=1` (L1077-1080). RMSNorm is switched to `rms_norm_batch_invariant` in `layers/layernorm.py` L108 |
| SGLang `batch_invariant_ops` (source `99f0be5615`, L1379-1404) | `mm`, `mm.out`, `addmm`, `_log_softmax`, `mean.dim`, `rms_norm`, `mm.dtype`, `bmm` | Triton persistent matmul with fixed per-dtype configs (L170-210). The segmented split is gfx95-only with a fixed segment count (L556-561). The MoE sum dispatch is pinned in BI mode (see INK-28) |
| Megatron (`batch_invariant_kernels.py` L1853-1856) | `mm`, `addmm`, `_log_softmax`, `mean.dim`, plus TE GEMM / RMSNorm / grouped-GEMM patches (L629-760) | |

None of them replaces `aten::sum` (used in every broadcast-reduction backward), `index_add_` / `scatter_add_`, or adds backward kernels. These are process-wide dispatcher overrides, not reusable per-op kernels.

---

## Building block: row-wise RMSNorm (used by INK-08 and INK-20)

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| Liger 0.8.4 | `liger_kernel/ops/rms_norm.py` `LigerRMSNormFunction` | same (weight, offset, casting modes) | **yes for D>256.** One program per row. For `BLOCK_SIZE<=256` and `n_rows>=32768` without `row_mode`, it switches to `_block_rms_norm_forward_kernel` (L479, L499-501): a row-count-dependent kernel switch. Measured BI at H=5376 (R2-R5) | **yes (measured R2-R5).** dx per row. dW uses per-SM partials `_dW[sm_count,N]` with `rows_per_program=ceil(M/sm_count)` (L539-548): deterministic, but the partition depends on M. The same block switch is at L561 | Training-usable. Pass `row_mode=True` to pin the kernel when D<=256 |
| Transformer Engine 2.20.2 | `pytorch/module/rmsnorm.py` -> `tex.rmsnorm_fwd` (C++, not inspected) | same | measured BI, H=5376 (R3, R5 with weights copied into params) | measured dx BI (R5); dW not checked | Megatron says the TE norm has an "M%32 reduction bit-class" held by 64-row alignment (`batch_invariant_kernels.py` L642-645), so it is not BI by construction for arbitrary M |
| FlashInfer `34bb66e4d0` | CUDA `include/flashinfer/norm.cuh` L62-160. On SM100 the default is CuTe DSL `flashinfer/norm/kernels/rmsnorm.py` L1320-1360 (selection `norm/__init__.py` L188-198) | same | **yes.** One block per row, block size from d only (norm.cuh L143-148). CuTe kernel compiled per (dtype, H, sm, contiguous). It switches to the strided kernel when `M*H > 2^31-1` (L1349-1350), so the kernel changes at very large M. Measured BI (R1) | no backward | inference only |
| vLLM 0.30.0 | `rms_norm_batch_invariant` (`determinism/batch_invariant.py` L924-1036) | same | **yes.** One program per row, `BLOCK_SIZE=1024` fixed (L1020-1023). With `residual` it calls the CUDA `ops.fused_add_rms_norm` instead (L1004), which is not the BI Triton kernel. Measured BI (R1) | no backward | the default path `ops.rms_norm` (CUDA) is not inspected |
| SGLang | BI mode `rms_norm` (source `99f0be5615` `batch_invariant_ops.py` L1080-1197, "adapted from vLLM" L1187) registered on `aten::rms_norm` (L1398); sgl_kernel CUDA rmsnorm | same | **yes.** Same structure as vLLM. sgl_kernel measured BI fwd (R2-R5) | no backward kernel; the override is forward-only (autograd behaviour not verified) | |
| FlashAttention `94e22c9066` | `flash_attn/ops/triton/layer_norm.py` `rms_norm_fn` | same (+ residual, dropout, zero-centered) | **within a process.** One program per row (L215). Autotune over `num_warps` keyed on N and flags, not M (L31-40, L163-165) | **within a process.** dx per row inside a loop over `rows_per_program=ceil(M/(8*SMs))` (L779-789). dW per-program partials then summed: deterministic. Autotune keyed on N (L471-473) | the template FLA's layernorm is derived from |
| FLA 0.5.2 | `fla/modules/layernorm.py` `rms_norm` | same | **no for D<=512.** The autotune key includes `NB=cdiv(T,2048)` (L191, L583-584), so it re-tunes as T grows. **Yes for D>512** (row kernel keyed on D, L267) | same split: L340, L460, L676-677 | measured BI at large H (R2). `fused_norm_gate` measured non-BI (R4) |
| Miles `05bd9cb2af` | `miles/kernels/norm/grouped_rmsnorm.py` L14-69 | building block: gain is `(1+w)`, output FP32 (L37) | **yes.** One program per (token, group), `BLOCK_C` from C only | **yes for dx** (L42-69, per row). dW is computed in callers (`hyper_connection/hc.py` L186), not reviewed | zero-centered gain |
| Megatron `52fbcbc18c` | `BatchInvariantRMSNormFn` (`custom_layers/batch_invariant_kernels.py` L1325-1384) | same (bug: `weight_eff` computed at L1339 is unused, L1345) | yes (Triton `mean_dim`) | **no.** Backward uses aten `.sum(dim=-1)` (L1378). Measured dx non-BI (R4) | |
| CUTLASS `0b55a2f691` | `tools/util/include/cutlass/util/device_rmsnorm.h` L44-180 | same (host utility) | yes: `grid(m)`, block from n (L165-174) | no backward | test/util code |
| verl, Vime | no own kernel; training uses TE / torch (R3) | | | | |

---

## INK-08 AttnRes (depth-wise softmax over normalized sources)

Our op normalizes **keys and values** (`rsqrt(mean(x^2)+eps)`, no norm weight), scales the query by `D^-0.5`, accepts an optional partial addend, and uses a two-pass softmax with a left-fold weighted sum. The Kimi reference used by every library below normalizes **keys only** (RMSNorm with a learned weight) and mixes the **raw** values. So none of them computes the same op.

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| Liger 0.8.4 | `liger_kernel/ops/attn_res.py` `LigerAttnResFunction` (L332-349). Kernels: fwd L33-108, bwd L116-201 | **different variant.** Keys `RMSNorm(v)*w_norm`, rounded to `w_norm` dtype before the dot (L76). Output `sum(alpha_i * v_i)` with raw v (L98-105). No query scale | **yes.** One program per token (L49). `BLOCK_D=next_pow2(D)`, `num_warps` from `BLOCK_D` only (L256-262). Fixed loops over sources | **dV yes** (per token). **dW_query / dW_norm: no.** `tl.atomic_add` across token programs (L200-201), so the order is run-to-run nondeterministic | The closest training-capable kernel. Reuse is blocked by value normalization, atomics, and the whole row held in registers |
| FLA 0.5.2 | `fla/ops/attnres/fused.py` `fused_attnres` (L506). Kernels L27-298; reference `naive.py` L16-83 | **different variant** (same Kimi form as Liger, plus `scale` and an optional fused output RMSNorm) | **within a process.** One program per token (L59), online softmax over source tiles of `BL`. Autotune over BL∈{1,2,4,8}, warps, stages, keyed on `(L2, D, flags)`, not tokens (L27-35). The online-softmax grouping changes with the chosen BL | **within a process.** dv per token (L135-245). dq/dw are column sums over tokens in a separate kernel with no atomics (L250-298, `BN` autotuned on N) | the Gluon backend is off by default (`FLA_ATTNRES_GLUON`, `backends/gluon.py` L741-742) |
| SGLang 0.5.21 | `sglang/srt/layers/attn_residual.py` (Kimi-K3 `AttnResidual`). Triton fallback: `_score_kernel` L120-155, `_combine_kernel` L157-206 | **different** (keys only, combined `norm_w*qk_w`, raw values, output RMSNorm) | **Triton path: yes.** One CTA per (token, source) and per (token, H-chunk), fixed `BLOCK_H` and `num_warps` (L235-266). **SM100 H=7168 fast path: not established.** CUDA TMA kernel config switches at `num_tokens<128` (`kernels/ops/attention/attn_res.py` L86-97) and is built with `--use_fast_math` (L61) | no backward | inference |
| FlashInfer `34bb66e4d0` | `flashinfer/kimi_k3_attn_res.py` (experimental, SM100/103, H=7168, K<=8) | **different** (Kimi-K3 form, output RMSNorm, BF16) | **no by construction.** The route is chosen by M (small-M cluster split, M bands; `experimental/cake_kimi_k3_attn_res/cake_backend.py` L238-298) | no backward | |
| vLLM 0.30.0 | `torch.ops._C.kimi_k3_attn_res` (`_custom_ops.py` L2847-2860), Kimi-K3 model code | different (Kimi-K3) | CUDA source not in the wheel | no backward | |
| Megatron, CUTLASS, FlashAttention, TE, verl, Vime, Miles | not found (searched `attn_res`, `AttnRes`, `attention_residual`, `AttentionResidual`) | | | | Megatron `wide_residual_layer.py` (sigmoid stream read/write) and mHC in Liger `ops/mhc.py` (atomics L285, L957, L1200, L1228), FlashInfer `mhc.py`, TE `triton/mhc.py`, Miles `kernels/hyper_connection` are hyper-connection mixers, a different op |

---

## INK-20 message gates (down GEMM, tanh gates, blend, optional RMSNorm)

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| all | tanh-gated blend `(1-tanh f)*dest + tanh g*msg` | **not found** (searched `1 - tanh`, `(1 - .*tanh`, `1 - tl.tanh`; hits are only GELU / softcap derivatives) | | | |
| torch / cuBLAS (default for every library) | `F.linear` | building block (down projection) | **no** (measured R1/R5: plain cuBLAS BF16 rows change from batch 2) | **no** (row-grad, R5) | |
| vLLM 0.30.0 BI mode | cuBLAS workspace starvation on SM90/SM100 (L1077-1080) | building block | measured BI to T=4096 BF16 (R5); not for FP32 (R1) | measured BI (R5) | process-wide env, no guarantee |
| SGLang BI mode | Triton persistent `mm` (L170-210, L508-567) | building block | **yes** by construction on CUDA; measured to T=4096 (R5) | measured BI (R5) | process-wide aten override |
| Megatron BI mode | `matmul_persistent` (L225), `mm_batch_invariant` (L552-575) | building block | measured BI (triton mode, R5) | measured BI (R5) | the `te_native` mode has non-BI row-grad (R3) |
| CUTLASS | GEMM kernels; epilogue `Tanh` / `Sigmoid` functors (`epilogue/thread/activation.h` L367, L408) | building blocks for a fused epilogue | yes with a data-parallel scheduler. **No with stream-K `DecompositionMode::Heuristic`**, whose split comes from problem size and SM count (`gemm/kernel/tile_scheduler_params.h` L828-915) | same | caller chooses |
| FLA 0.5.2 | `fla/modules/fused_norm_gate.py`, `layernorm_gated.py` | different gate (swish/sigmoid gated RMSNorm) | `fused_norm_gate` measured non-BI (R4); `layernorm_gated.rmsnorm_fn` measured BI (R4) | same as fwd (R4) | |
| Megatron | `streamwise_sigmoid_read/writeback` (wide residual) | different (sigmoid multi-stream) | n/a | n/a | |
| RMSNorm part | see the RMSNorm table | | | | |

---

## INK-13 sink gate `out * sigmoid(gate) * sigmoid(lse - sink_logit)`

`sigmoid(lse - s) = Z/(Z + e^s)`, so the sink factor equals the denominator correction of "softmax with a sink logit". Libraries do this either inside the attention kernel (per-head sink) or as a post-hoc rescale. Our sink logits are per token and head, `[T,H]`.

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| Megatron `52fbcbc18c` | `transformer/attention.py`: `_apply_sink_softmax_correction_varlen/_bshd` L864-908 (FP32 scale, cast). `_apply_output_gate` L1712-1719 (`x*sigmoid(gate.float())` under `jit_fuser`=`torch.compile`, `core/jit.py` L16-21) | **both factors, as two separate ops** with two roundings. Per-head sink `[H]`. The sink correction is on the dynamic-inference path only (docstring L1060-1071) | yes (elementwise) | **not by construction.** Row grads are elementwise except `d lse`, which needs a sum over head_dim (aten broadcast reduction; the same aten last-dim sum gave non-BI dx in Megatron's BI RMSNorm, R4) | |
| Vime `b9ecdf5d6b` | `vime_plugins/models/learnable_softmax_attention.py` L23-178: FA2 varlen, then `out*sigmoid(lse - offset)` (L73-76), custom backward | sink factor only, per-head offset, no output gate | yes (elementwise) | not established: `d_offset` and the per-row dot use torch `.sum` (L157-160) | the FA2 `deterministic` flag is passed through |
| vLLM 0.30.0 | gate: `models/qwen3_next.py` L457 `attn_output * torch.sigmoid(gate)`. Sinks: inside `v1/attention/ops/triton_unified_attention.py` (`sink_ptr` L188, L832-872) | gate in torch; sink fused into attention | gate yes. Attention: BI mode forces the 2D (unsegmented) path (L1046-1054) | no backward | inference |
| FlashInfer `34bb66e4d0` | in-kernel sinks (`include/flashinfer/attention/prefill.cuh` L1996; `prefill.py` `sinks` L351) | sink fused into attention | not reviewed (split-KV planning outside scope) | no backward | |
| FlashAttention `94e22c9066` | cute `learnable_sink` (`flash_attn/cute/interface.py` L695, L818-821). bwd `dsink` L2296-2305, L3119-3142 | sink fused into attention, per-head, with backward (SM90/SM100) | **no by construction** when `num_splits<1`: the split count comes from batch, heads and m-blocks (L413-420). Pin `num_splits=1` | dQ needs `deterministic=True` (L2646-2652) | |
| TE 2.20.2 | `DotProductAttention(softmax_type='learnable'/'off-by-one')` (`attention/dot_product_attention/dot_product_attention.py` L783, L960-963) | sink fused into attention (cuDNN) | C++ not inspected | C++ not inspected | |
| Liger, FLA, CUTLASS, verl, Miles (generic) | not found (searched `sink`, `softmax_offset`, `sigmoid(lse`) | | | | |

---

## INK-11 relative bias projection `[T,H,16] x [16,E]`

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| all generic code | not found as an op (searched `relative_logit`, `rel_logits`, `relative_bias`, `relative_attention_bias`) | | | | hits are T5-style bucket bias in FlashInfer `experimental/b12x/attention/paged` (different), FA cute `score_mod` tests, TE JAX |
| torch / cuBLAS, vLLM / SGLang / Megatron BI modes | GEMM, K=16 | building block | see the INK-20 GEMM rows | see INK-20 | our reference is an FP32 left fold in channel order; a tensor-core dot will not reproduce those bits |
| SGLang 0.5.21 (pointer, out of scope) | `sglang/kernels/ops/gemm/inkling_rel_proj.py` | Inkling-specific | docstring L1-5: CUDA kernel for small token counts, cuBLAS above, so it is a token-count dispatch | no backward | covered by the SGLang-model survey |

---

## INK-12 log scaling `q *= 1 + 0.1*log(max((pos+1)/8192, 1))`

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| vLLM 0.30.0 | `model_executor/models/llama4.py` `_get_attn_scale` L270-274, applied L304-306 | **different formula:** `log(floor((pos+1)/floor_scale) + 1)*attn_scale + 1`, a step function; ours is continuous with no `+1` inside the log | yes (elementwise torch) | torch autograd, elementwise (q only) | inference model code |
| SGLang (source `99f0be5615`) | `srt/models/llama4.py` L305-308 (`torch.compile` L310), L358 | same as vLLM | yes | n/a | |
| SGLang 0.5.21 (pointer, out of scope) | `kernels/ops/attention/log_scaling_tau.py`, `kernels/ops/elementwise/row_scale.py` | Inkling-specific per-row scale | | | covered by the SGLang-model survey |
| Megatron, TE, Liger, FLA, FA, FlashInfer, CUTLASS, Miles, verl, Vime | not found (searched `logn_attn`, `use_logn`, `attn_temperature`, `floor_scale`, `log_scaling`) | | | | |

Any eager elementwise implementation is BI. Choosing an implementation here is a question of the formula and fusion, not of BI.

---

## INK-07 QK L2 clip `x * min(thr/(||x||+1e-6), 1)`

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| all | **not found** (searched `qk_clip`, `l2.*clip`, `clamp(max=1`, `min(.*norm`) | | | | Megatron `qk_clip` (`transformer_config.py` L294-300, `attention.py` L2055-2082) is MuonClip, which rescales Q/K **weights** from max logits: a different op |
| FLA 0.5.2 | `fla/modules/l2norm.py` (`x*rsqrt(sum x^2 + eps)`, fwd + bwd, autograd L257-275) | building block | **no for D<=512** (head_dim): multi-row kernel autotuned on `(D, NB=cdiv(T,65536))` (L78-80, L169-172). Yes for D>512 (row kernel keyed on D, L21-23) | same structure (L112-115, L220) | |
| vLLM 0.30.0 | `vllm/third_party/flash_linear_attention/ops/l2norm.py` | building block | within a process: autotune key `D` only (L50-56) | no backward | |
| SGLang 0.5.21 | `sglang/kernels/ops/attention/fla/l2norm.py` | building block | **yes.** Autotune removed, fixed `BT=16, num_warps=8` (L92-106) | no backward (`L2NormFunction` has only `forward`, L283-288) | |
| TE 2.20.2 | `pytorch/ops/basic/l2normalization.py` + `jit.py` L194-232 (torch.compile'd composite) | building block (fwd + bwd) | not by construction: the reduction strategy is left to Inductor (not inspected) | same | |
| Megatron | `L2Norm` (`transformer/torch_norm.py` L76-106) | actually RMS normalization (`mean`, not sum) under `jit_fuser` | as TE | as TE | |
| verl | `models/transformers/qwen3_5.py` L164, L323 | delegates `use_qk_l2norm_in_kernel` to FLA | | | |
| Liger, FlashInfer (only inside KDA kernels), FA, CUTLASS, Miles, Vime | no standalone L2 norm | | | | |

---

## INK-28 expert merge (top-8 combine) + residual update

Our reference: FP32 left fold over the 8 slots of `row*weight`, cast once; then `(partial + attn) + mlp` in FP32, cast once.

| Library | Implementation | vs our op | BI fwd | BI bwd | Notes |
|---|---|---|---|---|---|
| **Megatron `52fbcbc18c`** | `transformer/moe/batch_invariant.py` `unpermute` L52-120 (used in BI mode, `moe_utils.py` L553-583) | **same combine arithmetic when `ep_size=1`, probs given, collective "ordered".** Per slot: `index_select` row, multiply by prob in FP32, `+=` into FP32 partial (L95-111), cast once. Differences: probs come from a dense `[T,E]` by expert id; FP64 accumulation when probs is None or the collective is "multimem" (L75-81); with EP>1, per-rank partials are summed first. No residual | **yes** (token-owned, eager elementwise + gather) | **d(rows): yes** (disjoint `index_add_`, exact). **d(probs): not by construction**: a sum over hidden through aten `sum_to_size`, the reduction measured non-BI in Megatron's RMSNorm dx (R4) | The closest match. The default non-BI path uses `index_add_` / `scatter_add_` (`moe_utils.py` L619-626) in expert-sorted order |
| vLLM 0.30.0 | `fused_moe/moe_fused_mul_sum.py` L9-84 | same combine (no residual) | **yes.** One CTA per token, FP32 `acc += a*w` in slot order, `BLOCK_K` from hidden only (L75-84). Triton may contract mul+add to FMA, so it can differ from an eager reference | no backward | used only by `fused_humming_moe.py` L928. The default `TopKWeightAndReduceContiguous` multiplies in the output dtype, then `ops.moe_sum` (`topk_weight_and_reduce.py` L107-120): two roundings, CUDA not inspected. `NaiveBatched` uses `index_add_` (L181) |
| SGLang | `moe_sum_reduce_triton` (0.5.21 `kernels/ops/moe/fused_moe_triton_kernels.py` L1188-1283). Dispatch in source `99f0be5615` `srt/layers/moe/moe_runner/triton_utils/fused_moe.py` L1066-1083 | building block: sums **pre-weighted** rows (weights applied in the down GEMM) | Triton kernel: **yes** (`BLOCK_M=1`, fixed `BLOCK_DIM=2048`, sequential over topk). The dispatch switches implementation at 32 tokens (torch.compile / Triton vs sgl_kernel CUDA), **except in BI mode** (L166-167) | no backward | |
| FlashInfer `34bb66e4d0` | `csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh` `finalizeMoeRoutingKernel` L1960-2041 | same combine (+ optional bias) | standalone finalize: **yes** (one block per token, FP32, k order). **Fused finalize in the GEMM2 epilogue: no**: `red.global` atomic adds (`cutlass_extensions/.../epilogue_moe_finalize.hpp` L406-461; `sm90_visitor_scatter.hpp` L252, L292), enabled per autotuned tactic (L4665-4680) | no backward | with EP all-to-all, the NoFilling grid is 8 x SMs (L2170-2175); still per-token sums |
| TE 2.20.2 | `moe_unpermute(merging_probs=...)` (`pytorch/permutation.py` L579-648 -> `common/triton/permutation.py` `_unpermute_kernel` L316-420) | same combine, but summed in `row_id_map` (expert-index) order, not slot order, so the bits differ from ours | **yes.** One program per (token, hidden block); the `BLOCK_SIZE` autotune (key `hidden_size`, L423-425) does not change per-element sums | **act grad: yes** (elementwise). **probs grad: within a process.** `tl.sum` over a `BLOCK_SIZE` lane accumulator (L518-520); `BLOCK_SIZE` autotuned by timing on `hidden_size` (L527-529); no atomics | the closest training-capable fused combine |
| Liger 0.8.4 | `ops/fused_moe_kernels.py` `_token_gather_weighted_sum_kernel` L536-602 (inside `LigerFusedMoEFunction` only) | same combine, embedded in a full MoE | within a process: one CTA per token; `BLOCK_K` (slot grouping) autotuned on `(H,K)` (L548-551) | **no:** route-weight grad `dS` via `tl.atomic_add` (L698-702) | not separable from the MoE |
| Miles `05bd9cb2af` | `miles/kernels/moe/fused_experts.py` `MoeSumReduceFunction` L357-380 | sum of pre-weighted rows (SGLang `moe_sum_reduce`) | as SGLang | sum backward is a broadcast (yes). **Route-weight grad: no**, `tl.atomic_add` in `fused_experts_bwd.py` L395-396 | |
| CUTLASS, FA, verl, Vime | not found (CUTLASS `examples/92_blackwell_moe_gemm` is grouped GEMM only; verl/Vime use Megatron/TE) | | | | |
| residual `partial+attn+mlp` | no fused 3-way add found | eager `(a+b)+c` is BI | | | |

---

## Reuse decision summary

- **No library computes the same op and is BI in both directions by construction, for any of the 7 ops.**
- **Near-miss INK-28: Megatron `moe/batch_invariant.py` `unpermute`.** It is BI forward, has the same FP32 slot-order arithmetic at EP=1, and its row gradients are BI. Its route-weight gradient goes through an aten reduction that is not BI, and it has no residual fusion.
- **Near-miss INK-28 forward only: vLLM `moe_fused_mul_sum`.** It is BI forward but has no backward.
- **INK-08:** Liger and FLA have training-capable AttnRes, but for the Kimi variant (raw values, weighted key norm). Liger's parameter gradients use atomics; FLA's bits depend on the autotune winner.
- **INK-13:** Megatron and Vime hold the two factors as separate torch ops. The sink factor is per head, and there are two roundings.
- **INK-20, INK-07, INK-12, INK-11:** no same-op implementation. The building blocks are GEMM, under the process-wide BI modes only, and L2/RMS norms, with the row-count caveats noted.
