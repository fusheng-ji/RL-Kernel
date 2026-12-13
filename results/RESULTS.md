# RFC #954 rows 10 / 11 / 08 / 24 on H100 (2026-12-13)

Pin `59e84bfa5a8ef4be9a326bb273cf4d27b682a9ab` (handoff `58e7cb4d5`), `run.sh` as written, one H100 (another job used a different GPU of
the same node at the same time). torch 2.13.0+cu130, CUDA 13.0, Triton 3.7.1; `CUDA_HOME` = the CUDA 13.0 toolkit (nvcc 13.0.88, the
same CUDA as torch), `LD_LIBRARY_PATH` empty (no libcudart on it). The README's one `-x -s` rerun of the failing file was not done
(on instruction: the failing gate is the result).

| Step | Result | passed | skipped | failed |
|---|---|---|---|---|
| S0 build + env | `build rc=0`; `(9, 0)`; `_C` in `<RLK>`; `det_gemm_sm90` / `fused_linear_logp_sm90` / `embedding_sm90_forward` / `swiglu_packed_forward` / `det_gemm_db_transposed` True, `det_gemm_rowwise_fwd_fp32` False; GPU 0 MiB before; tree clean before and after | - | - | - |
| S1a (cuBLASLt contract set) | **not green** | 161 | 11 | **4** |
| S1b (contract not set) | green | 115 | 61 | 0 |

Expected on H100: S1a about 164 / 11 / 0, S1b about 114 / 61 / 0.

**Failures (S1a, all `cublaslt_nosplitk`, the two GDN 5120 -> 48 projections), first line of each:**

* `test_forward_is_invariant_to_row_count_and_position[cublaslt_nosplitk-gdn_in_proj_b]`: `AssertionError: cublaslt_nosplitk/gdn_in_proj_b/fwd: slice [129:130]`
* `test_forward_is_invariant_to_row_count_and_position[cublaslt_nosplitk-gdn_in_proj_a]`: `AssertionError: cublaslt_nosplitk/gdn_in_proj_a/fwd: slice [129:130]`
* `test_weight_gradient_is_repeatable_and_independent_of_output_slicing[cublaslt_nosplitk-gdn_in_proj_b]`: `AssertionError: cublaslt_nosplitk/gdn_in_proj_b: dW rows [16:18]`
* `test_weight_gradient_is_repeatable_and_independent_of_output_slicing[cublaslt_nosplitk-gdn_in_proj_a]`: `AssertionError: cublaslt_nosplitk/gdn_in_proj_a: dW rows [16:18]`

**Skips:** all in the expected list. S1a: 11 x Triton det_gemm dW above 2**24 elements. S1b: the same 11, plus 50 x
`cublaslt_nosplitk: needs CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 at startup` (43 in
`tests/ops/gemm/test_det_gemm_qwen38_shapes.py`, 7 in `tests/layers/test_qwen38_27b_ffn.py`). No other skip.
S1b passed 115, one more than the README's "about 114".

**`-s` report lines:**

S1a:
```
[logp-vs-fp64] max_abs_logp_err=2.094e-05 max_abs_lse_err=1.075e-05
[bwd-vs-fp32] rel_dX_err=3.535e-03 rel_dW_err=3.252e-03
[embedding-raw-dW] repeatable=True permuted_equal=False
[dW-layout] cublaslt_nosplitk/attn_k_proj: permuted_equal=False zero_grad_padding_equal=True
[dW-layout] cublaslt_nosplitk/ffn_down: permuted_equal=False zero_grad_padding_equal=True
[dW-layout] cublaslt_nosplitk/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=True
[dW-layout] sm90/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] sm90/ffn_down: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] sm90/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] triton/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] triton/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
[ffn-dW-layout] cublaslt_nosplitk: gate_permuted_equal=False up_permuted_equal=False down_permuted_equal=False
[ffn-dW-layout] sm90: gate_permuted_equal=False up_permuted_equal=False down_permuted_equal=False
```

S1b:
```
[logp-vs-fp64] max_abs_logp_err=2.094e-05 max_abs_lse_err=1.075e-05
[bwd-vs-fp32] rel_dX_err=9.929e-03 rel_dW_err=3.252e-03
[embedding-raw-dW] repeatable=True permuted_equal=False
[dW-layout] sm90/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] sm90/ffn_down: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] sm90/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] triton/attn_k_proj: permuted_equal=False zero_grad_padding_equal=False
[dW-layout] triton/gdn_in_proj_b: permuted_equal=False zero_grad_padding_equal=False
[ffn-dW-layout] sm90: gate_permuted_equal=False up_permuted_equal=False down_permuted_equal=False
```

Redaction: paths replaced with `<RLK>`, `<OUT>`, `<ENV>`, `<CUDA13>`, `<HOME>`, `<TMP>` (in `junit.xml` as `&lt;RLK&gt;` etc.,
so the XML still parses); the node name with `node-b`. `build-tail.txt` is the last 3 lines of `build.log` with the paths replaced.
