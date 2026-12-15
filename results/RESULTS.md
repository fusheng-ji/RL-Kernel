# H100: RFC #954 rows 10, 11, 08, 24 on the test-qwen38-27b tip (2026-12-15)

One H100 (node-a, one GPU, 0 MiB in use at start), torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0, capability (9, 0).
`<RLK>` = `617b5874b86324a7a7c04c09eb0f9371de6c8062` (handoff `56e8e31f1`), the handoff's `run.sh` unchanged
(`MAX_JOBS=32`), step memory cap 256 GB. No rerun.

| Step | Result | As expected |
|---|---|---|
| S0 build + environment | `build rc=0`; capability (9, 0); `_C` inside `<RLK>`; `det_gemm_sm90 True`; `fused_linear_logp_sm90`, `embedding_sm90_forward`, `swiglu_packed_forward`, `det_gemm_db_transposed` True; `det_gemm_rowwise_fwd_fp32 False`; `tree-before.txt` and `tree-after.txt` empty | yes |
| S1a (contract exported, 176 tests) | **161 passed, 11 skipped, 4 failed** (39.47 s) | yes |
| S1b (no contract, 176 tests) | **115 passed, 61 skipped, 0 failed** (14.47 s) | yes |

**The four known `cublaslt_nosplitk` N = 48 failures (S1a): all four repeated**, with the same first lines:

| Test | First line |
|---|---|
| `test_forward_is_invariant_to_row_count_and_position[cublaslt_nosplitk-gdn_in_proj_b]` | `AssertionError: cublaslt_nosplitk/gdn_in_proj_b/fwd: slice [129:130]` |
| `test_forward_is_invariant_to_row_count_and_position[cublaslt_nosplitk-gdn_in_proj_a]` | `AssertionError: cublaslt_nosplitk/gdn_in_proj_a/fwd: slice [129:130]` |
| `test_weight_gradient_is_repeatable_and_independent_of_output_slicing[cublaslt_nosplitk-gdn_in_proj_b]` | `AssertionError: cublaslt_nosplitk/gdn_in_proj_b: dW rows [16:18]` |
| `test_weight_gradient_is_repeatable_and_independent_of_output_slicing[cublaslt_nosplitk-gdn_in_proj_a]` | `AssertionError: cublaslt_nosplitk/gdn_in_proj_a: dW rows [16:18]` |

**No other failure.** Every `sm90` and `triton` cell passed in both steps.

**Skips, all in the expected list:** S1a: the 11 Triton dW-above-2**24-elements cells ("Triton det_gemm tree reduction
launches ..."). S1b: the same 11, plus 50 `cublaslt_nosplitk` cells that need the startup contract ("cublaslt_nosplitk:
needs CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 at startup"). No other skip.

**`-s` report lines** (informational). Every `[dW-layout]`, `[ffn-dW-layout]` and `[embedding-raw-dW]` line has
`permuted_equal=False`. Bounds hold: `max_abs_logp_err` 2.094e-05 < 1e-3; `rel_dX_err` 3.535e-03 (S1a) / 9.929e-03
(S1b) < 2e-2. Same values as the first H100 round (2.09e-5; 3.5e-3 / 9.9e-3).

S1a:
    [dW-layout] sm90/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] sm90/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] sm90/ffn_down: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] cublaslt_nosplitk/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=True
    [dW-layout] cublaslt_nosplitk/attn_k_proj: permuted_equal=False zero_grad_padding_equal=True
    [dW-layout] cublaslt_nosplitk/ffn_down: permuted_equal=False zero_grad_padding_equal=True
    [dW-layout] triton/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] triton/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
    [ffn-dW-layout] sm90: gate_permuted_equal=False up_permuted_equal=False down_permuted_equal=False
    [ffn-dW-layout] cublaslt_nosplitk: gate_permuted_equal=False up_permuted_equal=False down_permuted_equal=False
    [embedding-raw-dW] repeatable=True permuted_equal=False
    [logp-vs-fp64] max_abs_logp_err=2.094e-05 max_abs_lse_err=1.075e-05
    [bwd-vs-fp32] rel_dX_err=3.535e-03 rel_dW_err=3.252e-03

S1b:
    [dW-layout] sm90/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] sm90/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] sm90/ffn_down: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] triton/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
    [dW-layout] triton/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
    [ffn-dW-layout] sm90: gate_permuted_equal=False up_permuted_equal=False down_permuted_equal=False
    [embedding-raw-dW] repeatable=True permuted_equal=False
    [logp-vs-fp64] max_abs_logp_err=2.094e-05 max_abs_lse_err=1.075e-05
    [bwd-vs-fp32] rel_dX_err=9.929e-03 rel_dW_err=3.252e-03
