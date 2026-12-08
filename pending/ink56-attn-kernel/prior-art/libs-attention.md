# INK-56 attention: library prior-art survey (source reading)

Date 2026-12-08. Read-only: source reading only, no runs, no installs. Rule (RFC #420): if a library implements this op and it is batch-invariant (BI), reuse it; otherwise write our own.

## The op

- GQA 24 query heads / 8 KV heads (group 3), head_dim 128, bf16 inputs; packed varlen documents (per-document causal mask); chunked prefill and paged decode (page 128) over a KV cache.
- Local layers: keys with `0 <= pos_q - pos_k <= 1023`. Full layers: all earlier keys of the document.
- Additive bias `score += rel[t, h, pos_q - pos_k]` for distances `< 1024`; `rel` is a learned per-query-token, per-head tensor `[T, Hq, 1024]`.
- Outputs fp32 context and natural-log LSE. Deterministic backward for dq, dk, dv, d_rel and the gradient through lse.
- Strict: the same bits for a query row whatever the batch, packing, chunking or paging; the training call must equal the decode call bitwise.

**BI by construction** (as in `survey/libs.md`): each output row is computed with a configuration that depends only on the row's own document position and fixed flags, never on batch size, packing offset, token count or timing; fixed reduction order; no atomics; no split-KV or autotune choice that sees the batch.

## Versions read

| Library | Version | Notes |
|---|---|---|
| FlashAttention | `94e22c9066` (2026-10-06) | `flash_attn/cute` (FA4), `hopper/` (FA3), `flash_attn/` (FA2 CUDA + Triton) |
| SGLang | source `99f0be5615` (2026-11-24) | Inkling-2 model and the vendored FA4 kernels. The local checkout is sparse; kernel files were read with `git show 99f0be5615:<path>`. The 0.5.21 wheel lacks `flash_fwd_sm100_bias_decode.py`, `rel_bias_presheared` and the Inkling-2 model, so source is cited |
| Miles | `1e1d3fe833` (2026-11-23) | TorchTitan Inkling-2 model and `miles_plugins/models/inkling`. `05bd9cb2af` (libs.md) has the plugin but not `backends/torchtitan_utils/models/inkling2` |
| torch | 2.13.0 (rlkernel env) | Main reading. Spot-checked torch 2.14.0 (local env). The Miles image runs 2.14.1, which was not available locally. Every 2.13 claim below was re-checked in 2.14.0 and holds there (2.14.0 line numbers in brackets) |
| FlashInfer | `34bb66e4d0` (2026-10-10) source | |
| vLLM | 0.30.0 wheel | |
| Transformer Engine | 2.20.2 wheel | Python only; cuDNN kernels not inspected |
| Megatron-LM | `52fbcbc18c` | |
| CUTLASS | `0b55a2f691` | |
| Liger-Kernel | 0.8.4 | |
| flash-linear-attention | fla-core 0.5.2 | |
| verl | `1d367a4f45` | |
| Vime | `b9ecdf5d6b` | |
| xformers | not installed in any local env, so not read | |

Measured facts taken as given (B200, Miles image; from the coordinator):
- (M1) SGLang FA4 `rel_bias` prefill with `num_splits=1, pack_gqa=False` is packing-invariant.
- (M2) With library defaults, the same call raises `pack_gqa only supported when qhead_per_kvhead divides 128` for GQA 3.
- (M3) torch flex_attention (Miles recipe) is not packing-invariant: it fails whenever a document's start offset changes. It is deterministic run to run.

Everything else below comes from reading source. **Inferred** marks claims that the code implies but that were not tested.

---

## 1. SGLang `99f0be5615`: the Inkling-2 serving path (priority 1)

### 1.1 Which call runs, with which settings

The model requires the FA4 backend: `srt/models/inkling_common/inkling2_attn.py` L461 (`assert serving_attention_backend(forward_batch) == "fa4"`). Each attention layer builds two `RadixAttention` objects:

| Object | Settings | Where |
|---|---|---|
| `self.attn` | `out_dtype=torch.float32`, `num_splits=1`, `pack_gqa=False`, `strided_lse=True`, `sliding_window_size=config.sliding_window_size - 1` on local layers | `inkling2_attn.py` L234-248 |
| `self.attn_padded` | Built only when `group > 1 and 128 % group != 0`, which holds for Inkling-2 (group 3). Pads each KV group with zero query heads up to 4 (`padded_group`). `pack_gqa=True`; `num_splits=0` (auto) on SM90 and `1` otherwise; fp32 out | L250-291 |

Layer-level `num_splits` / `pack_gqa` override the backend defaults (`srt/layers/attention/flashattention_backend.py` L1674, L1776-1777 for extend; L2380-2383, L2444-2445 for decode). The backend default is `num_splits = 1 if deterministic else 0` (L374-378). Deterministic inference also calls the vendored FA4 `set_batch_invariant(True)` (L96-103).

Forward-mode dispatch (`inkling2_attn.py` L474-597):

| Mode | Path | Kernel actually run |
|---|---|---|
| **Prefill / extend / chunked prefill** | `self.attn(..., rel_bias=rel_logits)` (L531, L548, L587). The backend's `forward_extend` calls `flash_attn_with_kvcache(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, ..., num_splits=1, out=fp32 buffer, rel_bias=..., pack_gqa=False)` (`flashattention_backend.py` L2064-2082). So prefill also reads K/V from the **paged** cache | Vendored FA4 `_flash_attn_fwd` with `page_table` and the **sheared bias**: `kernels/ops/attention/flash_attention_v4.py` L322-410 then `flash_attn/cute/interface.py` |
| **Decode (1 query per sequence)**, default fused prologue, bf16 KV | `compact=True` (L474-485; `fused_decode_prologue` conditions L257-270 hold for head_dim 128, d_rel 16, rel_extent % 128 == 0). Calls `attn(..., rel_bias_compact_decode=True, rel_bias_decode_epilogue=combine_gate_sink)` (L552-561). The backend then calls `rel_bias_partials(..., verify=False)` (`flashattention_backend.py` L2589-2607) | **A different kernel.** SM100: `paged_rel_bias_decode` (`flash_attn/cute/flash_fwd_sm100_bias_decode.py` L3560-3695), adapted from FlashInfer `gqa_decode.py` (header L1). SM90 / SM120: Triton `decode_partials` (`kernels/ops/attention/inkling2_decode_attention_sm90.py`). Partials are reduced by `combine_gate_sink` (`kernels/ops/attention/inkling2_attn.py` L149-187, L189-245) |
| **MTP verify** (a few queries per sequence) | `compact` on SM90, or with `SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL` when tokens <= 32 (`VERIFY_REL_BIAS_MAX_TOKENS`, L42, L479-484). Otherwise `padded` when tokens >= 8 (`PADDED_DECODE_MIN_TOKENS`, L39, L487-492), and then `attn_padded` with `num_splits = wave_fill_splits(...)` (L562-576, L45-56). Optionally a presheared bias (L496-521) | compact kernel, or FA4 with `pack_gqa=True` and a split count derived from batch size and SM count |
| Decode with an MXFP8 KV cache | FA4 `score_mod` + `aux_tensors=[rel_bias]` (L538-546) | FA4 score_mod path |

The FA4 wrapper defaults are `flash_attn_varlen_func(num_splits=1, pack_gqa=None)` (`flash_attention_v4.py` L181, L199-200) and `flash_attn_with_kvcache(num_splits=0, pack_gqa=None)` (L322, L349-350). `flash_attn_with_kvcache` always asks for the LSE (L407). Inkling-2 pins both settings at the layer, so these defaults do not apply to it.

### 1.2 Bias support and memory (FA4 sheared bias)

- `rel_bias` is a compact `[total_q, Hq, rel_extent]` tensor. The interface materializes a sheared copy of shape `(round_up(total_q, tile_m), Hq, rel_extent + 256)` (`interface.py` L1180-1195), with a prep kernel and an optional block-map cache (L1197-1279). This costs about 1.25x the size of `rel`, plus row rounding.
- Requirements: `rel_extent % 128 == 0`, `tile_n == 128`, `tile_m == 128` (L1153-1158). Local windows need `window_left + window_right + 1 == rel_extent` (L1159-1165), which holds for 1023 + 0 + 1 = 1024.
- `ShearingBias` asserts `128 % qhead_per_kvhead == 0` when `pack_gqa` is on (`flash_attn/cute/shearing_bias.py` L44-47). That is the (M2) failure: the default `pack_gqa = qhead_per_kvhead > 1` (`interface.py` L688-689) turns pack_gqa on for group 3. This is why the model pins `pack_gqa=False` on `self.attn` and pads to group 4 on `self.attn_padded`.
- Score_mod alternative: `get_inkling_relative_attention_score_mod` (`srt/models/inkling_common/attn.py` L62-92) gathers `aux[global_q, h, clamp(q + seqlen_k - seqlen_q - k)]` per element. It makes no extra copy beyond the `[T, H, E]` aux tensor.

### 1.3 Batch invariance and train == decode

- **Split-KV:** `num_splits < 1` uses `num_splits_heuristic(total_mblocks, num_SMs, num_n_blocks)`, where `total_mblocks = batch * heads_kv * m_blocks`, so the split count depends on the batch. SM90 decode uses its own short-span policy (`interface.py` L312-340, L946-955). Prefill on `self.attn` pins `num_splits=1`. An fp32 `out` with one split writes the single partial as the output (L976-983).
- **Query staging:** `q_stage = 2 if max_seqlen_q * qhead_per_kvhead > tile_m else 1` on SM10x (L874-879). So the CTA geometry depends on the batch's longest query segment. Whether this changes a row's bits is **not established**. (M1) suggests it does not on the prefill path tested.
- **Bias tile geometry:** `tile_bias = round_up8(seqlen_q_packgqa) if seqlen_q_packgqa < tile_m else tile_m` (L1166-1168), and it is part of the compile key (L1373-1440). SGLang states that the sheared-bias kernel **is not batch invariant**: "its bias tile geometry follows the query count, so the same absolute (q, k) pair accumulates in a different order for a few-query decode step than for a many-query prefill. Deterministic mode takes the score_mod path instead" (`srt/models/inkling_common/attn.py` L928-952, Inkling-1 model). The Inkling-2 model has no such switch: it always passes `rel_bias` (`inkling2_attn.py` L548, no `is_batch_invariant` reference).
- **Masking:** the vendored `BlockInfo` has a `batch_invariant` constexpr that masks every block instead of splitting masked and unmasked iterations at an m-block boundary. Its comment: "a row's bits depend on how many queries share the pass" (`flash_attn/cute/block_info.py` L161-166). It is only active after `set_batch_invariant(True)`, i.e. in deterministic-inference mode. Upstream FA4 lacks this (section 3).
- **K tiles** are indexed from the start of each sequence's K (`n_block * tile_n`, `block_info.py`). So K-tile alignment is document-relative in both the varlen and the paged layout (inferred from the n_block arithmetic).
- **Decode kernel (SM100):** `paged_rel_bias_decode` sets `tiles = batch * heads_k * query_tiles` and `splits = 64 // tiles` (or a wave-fill power of two when `num_sms` is passed), then clamps to the tile count (`flash_fwd_sm100_bias_decode.py` L3600-3616). The split count therefore depends on the **batch size**. The split reduction is a deterministic workspace reduction (L133-153). It returns the natural-log LSE (L3578-3580). It is a different kernel from prefill, with a different `sequence_tile` (128 or 256, L3604-3605) and a different reduction tree.
- **Decode kernel (SM90):** `max_splits = 2 * sms // (batch * heads_k)` and `splits = min(cdiv(span, block_n), max_splits)`, where "each split takes an equal share of the sequence's own keys" (`inkling2_decode_attention_sm90.py` L1-4, L144-146). This depends on batch size and sequence length.
- **Backward:** none. The vendored `FlashAttnFunc` / `FlashAttnVarlenFunc` define only `forward` (`interface.py` L2016-2211; searched `def backward`, `flash_bwd`: no matches). The vendored tree has no `flash_bwd*.py` files.

**Verdict.** Prefill with `num_splits=1, pack_gqa=False` is packing-invariant (M1). Decode runs a different kernel whose split count depends on the batch, and SGLang itself says the sheared-bias tile geometry makes decode and prefill accumulate in different orders. So train == decode does not hold. There is no backward. **Not reusable** for the strict op. It is useful as the semantic reference and as the speed baseline (FA4 prefill, compact decode).

### 1.4 SGLang Triton backend (score_mod)

- **Bias:** `relative_bias_score_mod(qk, q_pos, kv_pos, q_idx, head, mask, Aux0, ...)` adds `Aux0[q_idx, head, q_pos - kv_pos]` for `0 <= d < aux_len` (`kernels/ops/attention/score_mod.py` L14-56). This is exactly our bias, read from a compact `[T, H, E]` aux tensor with no copy. Inkling-1 uses it on non-FA4 backends (`srt/models/inkling_common/attn.py` L966-975).
- **Deterministic extend:** a unified one-stage kernel (`kernels/ops/attention/extend_attention.py` L1317-1324, L1631-1660). The grid is `(batch, heads, cdiv(max_len_extend, BLOCK_M))` (L1680). K tiles start at `start_k // BLOCK_N * BLOCK_N` relative to the sequence's KV start (L1391-1397). BLOCK sizes come from `_get_block_sizes_for_extend_attention(Lq, Lv)` (L1660-1662), with a gfx950-only `BLOCK_M=256` change that does not affect `BLOCK_N` (L1663-1668).
- **Decode:** a separate split-KV kernel with per-sequence `num_kv_splits`. Deterministic inference derives the split count from a fixed tile size, not from the batch (`kernels/ops/attention/decode_attention.py` L111-141, L312, L375).
- **LSE:** no LSE output (searched `lse` in `extend_attention.py`: no matches).
- **Backward:** none (inference only).
- **Train == decode:** different kernels (extend vs decode stage 1 + reduce), so inferred not equal.

**Verdict.** It has the bias op, and the extend path may be BI in deterministic mode (inferred; not measured). But it has no backward and no LSE, and decode uses a different kernel. **Not reusable** for the strict op.

---

## 2. torch flex_attention (priority 2) and the Miles recipe

### 2.1 How Miles calls it (`1e1d3fe833`)

- **TorchTitan Inkling-2:** `miles/backends/torchtitan_utils/models/inkling2/layers.py` L192-256.
  - `torch.compile(flex_attention, dynamic=True)` (L192-193).
  - `PackedDocs.block_mask` builds `create_block_mask(mask_mod, None, None, T, T)` over the **packed** sequence. `mask_mod` is causal & same doc & `q - k <= window` (L211-223).
  - `score_mod` gathers `rel_HTE[h, q_idx, clamp(q_idx - kv_idx)]` from a contiguous `[H, T, E]` copy of `rel` (L237-243). The copy costs `H*T*E` elements, e.g. 151M elements at T = 6144.
  - `enable_gqa=True`, `return_aux=AuxRequest(lse=True)` (L245-256).
- **Megatron plugin:** `miles_plugins/models/inkling/model.py` L63 sets the default backend to `flex` (env `MILES_INKLING_ATTN_BACKEND`). `flex_compiled` uses `mode="max-autotune-no-cudagraphs"` (`miles_plugins/models/inkling/ops.py` L231-238), and `_seg_flex` uses the same score_mod (`layers.py` L266-278). The other two backends are:
  - `te`: a dense bias, see section 5.
  - `fa4`: FA4 forward with score_mod and a backward that **recomputes through TE with a dense bias** (`ops.py` L281-330).

### 2.2 Bias, window, varlen, paging, LSE

- **Bias:** `score_mod` with captured buffers supports the bias directly (memory: the captured `[H, T, E]` tensor).
- **Window and varlen:** through `mask_mod` + BlockMask.
- **Paging:** not built in; vLLM's flex backend builds a BlockMask over physical pages (section 6).
- **LSE:** `AuxRequest(lse=True)` (`nn/attention/flex_attention.py` L227-234). The kernel works in log2 and converts with `lse * ln2` (L2431-2443), which adds one extra rounding.

### 2.3 Batch invariance

- **Block mask is in absolute token space.** `create_block_mask(..., BLOCK_SIZE=128)` (`_DEFAULT_SPARSE_BLOCK_SIZE = 128`, `nn/attention/flex_attention.py` L388 [2.14.0: L444], `create_block_mask` L1838-1845). It tiles the packed `[T, T]` index space starting at token 0, not at the document start. The forward kernel iterates KV in tiles of `BLOCK_N` inside each 128 sparse block (static assert `SPARSE_KV_BLOCK_SIZE % BLOCK_N == 0`, `_inductor/kernel/flex/templates/flex_attention.py.jinja` L33).
- **Order:** partial (masked) blocks first, then full blocks (L141-163 partial, L170-189 full; same lines in 2.14.0).
- **Consequence:** the KV tile boundaries seen by a row, the partial/full classification and therefore the online-softmax order all move when a document's start offset changes. This explains (M3).
- **Block config:**
  - Defaults are per arch (`_inductor/template_heuristics/triton.py` L1382-1421, CUDA).
  - Under `max_autotune` the autotune list is added (L1386-1389) and the winner is chosen by timing. The Miles plugin enables this (`ops.py` L237). The config can then differ between processes and shapes (inferred).
  - TorchTitan uses default `torch.compile` (no max-autotune), so the default config applies.
- **Flex decoding** is used for query length < 128 with static batch and heads (`_inductor/kernel/flex/flex_decoding.py` L40-70). Its split count is `SPLIT_KV = num_SM // (B * Hkv) * 2` (`get_split_k` L124-135, default at L251 [2.14.0: L159]), which depends on the batch. With `dynamic=True` the batch dimension may be symbolic, and then the main kernel is used (L42-45, L53). The decode/prefill choice therefore depends on compile-time shape facts (inferred).

### 2.4 Backward

- **dq:** a loop over KV blocks per query block. **dk / dv:** a loop over query blocks, plus a loop over the GQA heads inside one program (`flex_backwards.py.jinja` L84-210 dq; L226-360 dk/dv, `for off_g in range(0, GQA_SHARED_HEADS)` L277). The grid docstring says the kernel parallelizes over batch * kv_heads specifically to avoid atomics (`_inductor/kernel/flex/flex_attention.py` L545-555). No `atomic` appears in any template (2.13 and 2.14.0).
- **d_rel (captured-buffer gradient):** written by `zeros_and_scatter_lowering` into an fp32 buffer with `scatter_mode="atomic_add"` (`_inductor/kernel/flex/common.py` L52-86 [2.14.0: L109, L157]), from inside the dq or dk/dv inner loop (`flex_backwards.py.jinja` L569-595, L805-835).
  - For this bias, each in-range `(t, h, d)` element gets exactly one nonzero contribution. The clamped indices 0 and 1023 also receive zero-valued adds from masked or out-of-range pairs. So the result is order-independent except possibly for the sign of zero (inferred).
- **Determinism:** consistent with (M3), deterministic run to run. Not BI, because the forward tile alignment carries into the recomputed backward.
- **FLASH backend (CuteDSL FA4):** rejects captured-buffer gradients ("Input buffers require gradients (not supported by flash attention backward)", "NYI: ... doesn't support captured grads yet", `_inductor/kernel/flex/flex_flash_attention.py` L346-349, L559-571 [2.14.0: L360, L608-615]). So d_rel needs the Triton backend.

**Verdict.** It has the bias op and a deterministic backward with d_rel. It is not packing-invariant (M3), the decode path uses a split count that depends on the batch, and train == decode does not hold. **Not reusable.** It remains the training reference the strict kernel is compared against.

---

## 3. FlashAttention `94e22c9066` (priority 3)

### 3.1 FA4 (`flash_attn/cute`)

- **Bias:** through `score_mod` + `aux_tensors` (`interface.py` L4167-4195: `num_splits=1`, `pack_gqa=None`, `deterministic=False`, `score_mod`, `score_mod_bwd`, `aux_tensors`, `return_lse`). The tests contain a `score_mod_rel_bias` that adds `|q - kv|` with no learned tensor (`tests/cute/score_mod_definitions.py` L45-49), and per-head / per-position bias examples using aux tensors (L180-240). There is no sheared `rel_bias` upstream (that exists only in the SGLang vendored copy).
- **Window, varlen and paged:** `window_size`, `cu_seqlens_*`, and `page_table` (which requires `seqused_k`, not `cu_seqlens_k`; L763-768). **LSE:** `return_lse`.
- **Split-KV:** `num_splits < 1` uses `num_splits_heuristic(total_mblocks, num_SMs, num_n_blocks, 128)` with `total_mblocks = batch * heads_kv * (...) * m_blocks` (L315, L405-433), so it depends on the batch. Pinning `num_splits=1` removes this.
- **pack_gqa:** the default is `pack_gqa = qhead_per_kvhead > 1` (L999-1000), which changes the m-tile row grouping.
- **Query staging:** `q_stage = 2 if max_seqlen_q * (qhead if pack_gqa else 1) > tile_m` (L386-391), which depends on the batch's longest query segment.
- **Masking:** `BlockInfo.get_n_block_min_causal_local_mask` splits masked and unmasked iterations by m-block, with no batch-invariant option (`block_info.py` L130-145; searched `batch_invariant` in `flash_attn/cute`: no matches). SGLang's patch comment (section 1.3) says this split makes a row's bits depend on how many queries share the tile. vLLM disables FA4 in BI mode: "FA4 currently uses batch-shape-dependent scheduling heuristics on SM100+, which breaks batch invariance" (vLLM `v1/attention/backends/fa_utils.py` L169-175).
- **Backward:**
  - `score_mod_bwd` is required with `score_mod` (L2541-2542).
  - The autograd `backward` returns `None` for every aux tensor (L3868, L4058), so there is **no d_rel**.
  - dQ is accumulated with fp32 atomics (`utils.py` L484-500, `atomic_add_fp32`). `deterministic=True` adds dQ (and, under GQA, dK/dV) semaphores to fix the order (L2646-2652).
- **Train == decode:** both are the same `FlashAttentionForwardSm100` class, compiled with different keys (paged vs varlen, `q_stage`). They are not established to match bitwise.

**Verdict.** Bias via score_mod is possible. The defaults are not BI, there is no d_rel, and upstream has no BI masking mode. **Not reusable.**

### 3.2 FA2 / FA3

- **FA2 CUDA:** only `alibi_slopes`, i.e. `-slope * |i - j|` (`flash_attn/flash_attn_interface.py` L1048, L1267).
- **FA2 Triton:** a dense bias of shape `(1, Sk)` or `(Sq, Sk)` broadcast to `[B, H, Sq, Sk]` (`flash_attn/flash_attn_triton.py` L825-840). It has no varlen ("doesn't support different sequence lengths", L38). Its backward asserts "FlashAttention does not support bias gradient yet" (L1040, L1088, L1136), and dq uses `ATOMIC_ADD` in the sequence-parallel config (L389, L640-646, L800).
- **FA3 (`hopper/`):** no bias or score_mod parameter (`hopper/flash_attn_interface.py`: only docstring mentions of alibi at L778, L857).

**Verdict.** Not this op.

---

## 4. FlashInfer `34bb66e4d0`

- **Bias:**
  - Built-in options are a custom boolean mask, `logits_soft_cap`, ALiBi and sinks; none is an additive learned table.
  - A per-query, per-head, distance-indexed bias needs a JIT custom variant: `REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx)` (`include/flashinfer/attention/variant_helper.cuh` L41-47), called from prefill (`prefill.cuh` L1574-1624) and decode (`decode.cuh` L91). Extra tensors are passed with `gen_customize_batch_prefill_module(..., additional_tensor_names, ...)` (`flashinfer/jit/attention/modules.py` L2002-2020).
  - That would be our own code inside their template (inferred feasible).
- **Batch invariance:**
  - **Prefill tile:** `cta_tile_q = FA2DetermineCtaTileQ(avg_packed_qo_len)` uses the **batch average** packed query length (`include/flashinfer/attention/scheduler.cuh` L612-619; thresholds 64 / 16 in `include/flashinfer/utils.cuh` L411-460).
  - **Warp layout:** `cta_tile_q <= 16` selects a 1x4 warp layout, which splits KV across 4 warps and merges them, while larger tiles use 4x1 (`prefill.cuh` L115-129). The reduction order therefore depends on the batch.
  - **Decode split-KV:** a binary search over the batch's page counts against the grid size (`scheduler.cuh` L151-210).
  - **BI knobs:** `fixed_split_size` / `disable_split_kv` give "deterministic softmax score reduction in the merge_states kernel, and therefore batch-size invariant outputs" (`flashinfer/prefill.py` L2740-2750). They do not fix `cta_tile_q`. vLLM's BI mode sets them (vLLM `v1/attention/backends/flashinfer.py` L707-710).
- **LSE:** log2 by default, with a `lse_base="ln"` option (`prefill.py` L3333, L3431-3432).
- **Backward:** none (searched `autograd` and `def backward` in `prefill.py` and `decode.py`: no matches).
- **Train == decode:** different kernels (`BatchDecodeWithPagedKVCacheKernel` vs prefill).

**Verdict.** **Not reusable.**

---

## 5. Transformer Engine 2.20.2

- **Bias:** `core_attention_bias_type="post_scale_bias"` with a dense `core_attention_bias` of shape `bhss`, `1hss`, `b1ss`, `11ss` or `111s` (`attention/dot_product_attention/utils.py` L1549-1562). Miles builds it as a gathered `[1, H, T, T]` tensor with `-1e9` across documents (`miles_plugins/models/inkling/ops.py` L241-278; plugin `layers.py` L187-213).
  - Memory is O(H·T²): 0.9G elements at T = 6144, i.e. 3.6 GB fp32 for the gather and 1.8 GB bf16 for the bias.
  - FlashAttention is disabled for any pre/post-scale bias (`utils.py` L1517-1527).
  - THD + bias is disabled only under context parallelism (L1314-1319, L1341-1346).
  - dbias is not supported for `111s` (L1569-1577).
- **Determinism:**
  - Enabled by `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` (`dot_product_attention.py` L949-950).
  - With it set, FusedAttention (cuDNN, F16 arbitrary seqlen) is disabled when training on arch < sm90 or when the bias requires a gradient: "Disabling FusedAttention for determinism reasons with post_scale_bias" (`utils.py` L1726-1787).
  - A deterministic d_rel therefore falls back to `UnfusedDotProductAttention`, which materializes `[B, H, S, S]` scores (inferred from the backend table at L1730-1739).
- **cuDNN score_mod (experimental):**
  - `DotProductAttention(score_mod, score_mod_bprop, score_mod_tensors, ...)` (`dot_product_attention.py` L1962-1965, L2172-2185).
  - It is unsupported with THD, any `attn_mask_type`, `window_size`, KV caching, CP or CUDA graphs (`utils.py` L868-925).
  - Its backward returns `None` for the score_mod tensors (`attention/dot_product_attention/flex_attention.py` L747-760).
- **Batch invariance:** the cuDNN plans are C++ and not inspected.

**Verdict.** The bias works only as a dense, quadratic-memory tensor, and deterministic d_rel forces the unfused path. There is no paged decode. **Not reusable.** It serves as the reference for the Miles `te` / `fa4` backward.

---

## 6. vLLM 0.30.0

- **`v1/attention/ops/triton_unified_attention.py`:**
  - **Bias:** `alibi_slopes` (L392-393) and `qq_bias`, a `[q_len, q_len]` query-to-query table for keys inside the current query chunk. It is indexed by key position minus `context_len` and has no head dimension (L396-397; `triton_attention_helpers.py` L441-454). This is not our bias (no per-head table, no reach into the cache).
  - **BI mode:** forces the 2D kernel (L1041-1055). In 2D mode prefill and decode share `TILE_SIZE_PREFILL = 32` (L789-804, L983-1001, L1082-1088).
  - **Tile alignment:** KV tiles are `j * TILE_SIZE` from the sequence start (L426), which is document-relative.
  - **`BLOCK_M`:** 16 for group <= 16 (L937-940).
  - No LSE (searched `lse`: no matches). No backward.
  - It is the closest design to ours (one kernel, sequence-relative tiles), but it lacks the bias, the LSE and the backward.
- **Flex backend (`v1/attention/backends/flex_attention.py`):**
  - Has a user `score_mod` hook with physical-to-logical index translation (L649-685).
  - BI mode pins `BLOCK_M = BLOCK_N = 16` and `IS_DIVISIBLE=False` (L1236-1237, L1400-1401), and forces the main flex kernel, not flex decoding (L1427-1429).
  - The direct BlockMask is built over 16-token query groups of the *packed batch*, with the union of every page those sequences use (L687-817). Pages are document-aligned, but the query grouping and the visited KV set depend on batch mates (inferred).
  - No backward wired for training.
- **Other backends in BI mode:** FA4 is disabled (`fa_utils.py` L169-175). The FA2/3 backend sets `max_num_splits = 1` (`flash_attn.py` L817-818). FlashInfer uses fixed split sizes (`flashinfer.py` L707-710).

**Verdict.** **Not reusable** (no bias op, no backward, no LSE).

---

## 7. The rest

- **Megatron-LM `52fbcbc18c`:** T5 bucketed relative bias `RelativePositionEmbedding`, an embedding of `num_buckets x heads` materialized as `[1, H, Sq, Sk]` (`megatron/core/models/common/embeddings/relative_pos_embedding.py` L21-180). It is passed to TE as `post_scale_bias` (`megatron/core/extensions/transformer_engine.py` L2472). Different op (bucketed, shared across queries), and it inherits TE's limits.
- **CUTLASS `0b55a2f691`:**
  - Example 41 has a dense bias `[num_heads, num_queries, num_keys]` (`examples/41_fused_multi_head_attention/kernel_forward.h` L175, L300-301) with `grad_bias` (`kernel_backward.h` L659, L671). Its backward accumulates through `atomicAdd` (L175-188) and split-keys (L250, L638-640, L737-773).
  - Examples 77 / 88 (Blackwell / Hopper FMHA) have masks only (`examples/77_blackwell_fmha/collective/fmha_fusion.hpp` L41-280; searched `bias`: no matches).
  - Verdict: not this op.
- **Liger-Kernel 0.8.4:** not found (searched `score_mod`, `rel_bias`, `relative`, `alibi`). `fused_neighborhood_attention.py` (2D neighborhood attention that materializes attention weights) and `multi_token_attention.py` (a conv over scores) are different ops.
- **fla-core 0.5.2:** `ops/attn/parallel.py` is softmax attention with `g_cumsum` (gated decay, `g_q - g_k`), `sink_bias` and `window_size` (L20-25, L516-523), with a backward. It has no learned distance table. The KV tile `BS = min(64, next_pow2(T))` depends on the token count (L531-533). Different op.
- **verl `1d367a4f45`:** not found (searched `score_mod`, `rel_bias`, `attn_bias`, `alibi`, `relative_attention_bias`). It calls FA2 or flex for standard models.
- **Vime `b9ecdf5d6b`:** not found. It only passes `alibi_slopes=None` to FA2 (`vime_plugins/models/learnable_softmax_attention.py` L147).
- **xformers:** not installed locally, so not read.

---

## Decision table

| Library | Has this bias op? | BI fwd | BI / deterministic bwd | train == decode bits | Verdict |
|---|---|---|---|---|---|
| SGLang FA4 `rel_bias` (vendored, `99f0be5615`) | **yes** (sheared copy, about 1.25x `rel`) | prefill with `num_splits=1, pack_gqa=False`: packing-invariant (M1). Library defaults: error for GQA 3 (M2) | **no backward** | **no**: decode is a different kernel (`paged_rel_bias_decode`, `splits = 64 // (batch*heads_k*...)`). SGLang states that the sheared kernel's tile geometry follows the query count | own kernel; keep as semantic reference and speed baseline |
| SGLang FA4 `score_mod` | yes (gather from aux) | only with `set_batch_invariant(True)` + `num_splits=1` (inferred, not measured) | no backward | not established (`q_stage` and compile keys differ) | own kernel |
| SGLang Triton backend | **yes** (`relative_bias_score_mod`) | deterministic extend kernel: plausibly yes (inferred) | no backward, no LSE | no (separate decode kernel) | own kernel |
| torch flex_attention 2.13 / 2.14.0 (Miles recipe) | **yes** (score_mod + captured `[H,T,E]`) | **no**: block mask and KV tiles aligned to absolute packed index (M3); autotune in the Miles plugin | deterministic (no atomics in templates; d_rel atomic scatter is effectively order-free, inferred), not BI. FLASH backend: no captured grads | no (flex decoding split = `num_SM//(B*Hkv)*2`) | own kernel; flex stays the training reference |
| FlashAttention FA4 cute (upstream) | via score_mod (no d_rel) | no: `num_splits` heuristic, `pack_gqa`/`q_stage` defaults, mask boundary per m-block | dQ via atomics; `deterministic=True` uses semaphores. No aux grads | not established | own kernel |
| FA2 / FA3 | no (ALiBi only; FA2-Triton dense bias, no varlen, no bias grad) | n/a | n/a | n/a | no |
| FlashInfer | only via a custom JIT `LogitsTransform` | no: `cta_tile_q` from the batch-average query length; decode split search | no backward | no (separate decode kernel) | no |
| Transformer Engine | dense `[1,H,T,T]` post_scale_bias (O(H·T²)); cuDNN score_mod (no THD/mask/window, no tensor grads) | cuDNN not inspected | deterministic + bias grad disables fused (falls back to unfused dense) | no paged decode | no |
| vLLM triton_unified | no (ALiBi, `qq_bias` only) | BI mode: 2D kernel, tile 32, sequence-relative | no backward | design is train == decode (same 2D kernel), but no bias / LSE | no |
| vLLM flex backend | score_mod hook | BI mode pins 16x16 blocks; query groups span the packed batch (inferred not BI) | no training backward | no | no |
| Megatron-LM | no (T5 buckets via TE) | via TE | via TE | n/a | no |
| CUTLASS | dense bias (ex41) | not this op | atomics | n/a | no |
| Liger, fla, verl, Vime | no | | | | no |
| xformers | not installed (not read) | | | | n/a |

**Conclusion.** No library provides this op with all four properties: the per-query, per-head distance bias; a BI forward; a deterministic backward including d_rel; and a training call that equals the decode call bitwise. Two come close but are not reusable for the strict requirement:
- SGLang's FA4 sheared-bias forward is packing-invariant for prefill, but has no backward and uses a separate decode kernel with batch-dependent splits.
- flex_attention has the bias and a deterministic backward, but its tiles follow the absolute packed index.

Per RFC #420, INK-56 keeps its own Triton kernel. Its design choices are the ones the libraries miss: key tiles aligned to document position; one source for training, chunked and paged calls; no split-KV; no atomics; launch configs fixed per arch.
