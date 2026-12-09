# #872 T25 P3a round 3: dgrad / wgrad and the cached det path on H100 (handoff `1699a786b`, code `311aef755`)

One node, 2 GPUs (one Slurm step, limit 45 min). Times CET, 2026-12-09: T0 21:08-21:11, T0b 21:11-21:11, H12 21:11-21:12, H3 21:12-21:12.

T0: `env.txt` ends with `True True True`; `tests.txt`: 64 passed, 1 skipped in 6.50s (pytest exit=0).
T0b (`tests-autograd.txt`): 1 passed, 24 deselected, 1 warning in 5.32s.

`rc.txt`:

```
T0 exit=0
T0b exit=0
H2 exit=0
H1 exit=0
H3 exit=0
```

## H1 fwd, H2 dgrad, H3 wgrad

### H1 fwd (`H1/bench-fwd.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_det_cached": "_BlasBackend.Cublaslt", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "op": "fwd", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | det_cached wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|---|
| 1x1536x2048 | 85.7 / 85.5 / 85.7 | 83.7 / 83.5 / 83.6 | 76.5 / 76.2 / 76.4 | 43.5 / 43.3 / 43.4 | 79.3 / 79.0 / 79.2 |
| 1x2048x768 | 86.6 / 86.4 / 86.5 | 84.8 / 84.5 / 84.7 | 76.8 / 76.6 / 76.8 | 46.2 / 46.0 / 46.1 | 78.6 / 78.3 / 78.5 |
| 2048x1536x2048 | 85.9 / 85.7 / 85.9 | 84.7 / 84.5 / 84.7 | 76.4 / 76.1 / 76.3 | 46.0 / 45.8 / 45.9 | 78.9 / 78.7 / 78.9 |
| 2048x2048x768 | 88.0 / 87.7 / 87.9 | 84.9 / 84.7 / 84.8 | 76.5 / 76.3 / 76.4 | 46.5 / 46.3 / 46.5 | 78.7 / 78.5 / 78.6 |
| 256x1536x2048 | 86.2 / 86.0 / 86.1 | 85.0 / 84.8 / 84.9 | 77.0 / 76.7 / 76.9 | 46.3 / 46.1 / 46.3 | 79.2 / 79.0 / 79.1 |
| 256x2048x768 | 86.3 / 86.0 / 86.2 | 84.7 / 84.4 / 84.6 | 76.5 / 76.3 / 76.5 | 46.2 / 46.0 / 46.2 | 79.1 / 78.9 / 79.0 |
| 32x1536x2048 | 87.0 / 86.8 / 86.9 | 84.4 / 84.2 / 84.4 | 76.8 / 76.5 / 76.7 | 46.3 / 46.2 / 46.3 | 79.5 / 79.3 / 79.5 |
| 32x2048x768 | 86.5 / 86.2 / 86.4 | 85.3 / 85.1 / 85.2 | 77.0 / 76.8 / 76.9 | 46.6 / 46.4 / 46.6 | 79.1 / 78.8 / 79.0 |
| 4x1536x2048 | 86.6 / 86.4 / 86.5 | 84.2 / 84.0 / 84.2 | 76.3 / 76.1 / 76.3 | 46.2 / 46.0 / 46.1 | 79.1 / 78.9 / 79.1 |
| 4x2048x768 | 86.3 / 86.1 / 86.2 | 85.1 / 84.9 / 85.0 | 76.6 / 76.4 / 76.5 | 46.1 / 45.9 / 46.0 | 78.8 / 78.6 / 78.7 |

Kernel names per path (union over shapes):

- `det`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `det_cached`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `lt_cached`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `mm`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `mm_lt`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det_cached` bits equal to `det`: 10 / 10 shapes
- `det` bits equal to `mm_lt`: 10 / 10 shapes

### H2 dgrad (`H2/bench-dgrad.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_det_cached": "_BlasBackend.Cublaslt", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "op": "dgrad", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | det_cached wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|---|
| 1x1536x2048 | 81.6 / 81.4 / 81.5 | 79.9 / 79.7 / 79.8 | 76.4 / 76.2 / 76.4 | 43.3 / 43.1 / 43.3 | 78.8 / 78.6 / 78.7 |
| 1x2048x768 | 81.2 / 81.0 / 81.1 | 79.9 / 79.7 / 79.8 | 76.5 / 76.2 / 76.4 | 46.0 / 45.8 / 45.9 | 79.0 / 78.8 / 78.9 |
| 2048x1536x2048 | 81.8 / 81.6 / 81.8 | 79.7 / 79.5 / 79.7 | 76.5 / 76.3 / 76.4 | 46.4 / 46.2 / 46.3 | 78.8 / 78.5 / 78.7 |
| 2048x2048x768 | 81.4 / 81.1 / 81.3 | 79.4 / 79.2 / 79.3 | 77.1 / 76.9 / 77.0 | 46.2 / 46.1 / 46.2 | 79.1 / 78.9 / 79.0 |
| 256x1536x2048 | 81.6 / 81.4 / 81.6 | 79.3 / 79.1 / 79.2 | 77.6 / 77.4 / 77.6 | 46.0 / 45.8 / 45.9 | 79.0 / 78.8 / 78.9 |
| 256x2048x768 | 81.9 / 81.7 / 81.8 | 79.5 / 79.3 / 79.4 | 76.3 / 76.1 / 76.2 | 45.9 / 45.8 / 45.9 | 78.8 / 78.6 / 78.7 |
| 32x1536x2048 | 81.4 / 81.2 / 81.3 | 79.5 / 79.3 / 79.4 | 76.6 / 76.4 / 76.5 | 46.3 / 46.1 / 46.2 | 79.1 / 78.8 / 79.0 |
| 32x2048x768 | 82.0 / 81.7 / 81.9 | 80.2 / 79.9 / 80.1 | 76.8 / 76.5 / 76.7 | 46.3 / 46.1 / 46.2 | 79.4 / 79.1 / 79.3 |
| 4x1536x2048 | 82.4 / 82.2 / 82.3 | 79.7 / 79.5 / 79.6 | 76.9 / 76.7 / 76.8 | 46.3 / 46.1 / 46.2 | 78.9 / 78.7 / 78.9 |
| 4x2048x768 | 81.6 / 81.4 / 81.5 | 79.6 / 79.4 / 79.5 | 77.1 / 76.9 / 77.0 | 46.0 / 45.8 / 45.9 | 79.0 / 78.7 / 78.9 |

Kernel names per path (union over shapes):

- `det`: `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT`, `nvjet_tst_64x16_64x16_4x2_h_bz_NNT`, `nvjet_tst_64x40_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_NNT`, `nvjet_tst_64x8_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_NNT`, `nvjet_tst_96x128_64x6_2x1_v_bz_NNN`
- `det_cached`: `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT`, `nvjet_tst_64x16_64x16_4x2_h_bz_NNT`, `nvjet_tst_64x40_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_NNT`, `nvjet_tst_64x8_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_NNT`, `nvjet_tst_96x128_64x6_2x1_v_bz_NNN`
- `lt_cached`: `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT`, `nvjet_tst_64x16_64x16_4x2_h_bz_NNT`, `nvjet_tst_64x40_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_NNT`, `nvjet_tst_64x8_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_NNT`, `nvjet_tst_96x128_64x6_2x1_v_bz_NNN`
- `mm`: `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT`, `nvjet_tst_64x16_64x16_4x2_h_bz_NNT`, `nvjet_tst_64x40_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_NNT`, `nvjet_tst_64x8_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_NNT`, `nvjet_tst_96x128_64x6_2x1_v_bz_NNN`
- `mm_lt`: `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT`, `nvjet_tst_64x16_64x16_4x2_h_bz_NNT`, `nvjet_tst_64x40_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_NNT`, `nvjet_tst_64x8_64x16_2x4_h_bz_NNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_NNT`, `nvjet_tst_96x128_64x6_2x1_v_bz_NNN`

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det_cached` bits equal to `det`: 10 / 10 shapes
- `det` bits equal to `mm_lt`: 10 / 10 shapes

### H3 wgrad (`H3/bench-wgrad.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_det_cached": "_BlasBackend.Cublaslt", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "op": "wgrad", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | det_cached wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|---|
| 1x1536x2048 | 83.5 / 83.2 / 83.4 | 81.3 / 81.0 / 81.2 | 74.9 / 74.7 / 74.8 | 41.1 / 40.9 / 41.0 | 77.4 / 77.2 / 77.4 |
| 1x2048x768 | 83.1 / 82.8 / 83.0 | 81.3 / 81.0 / 81.2 | 75.4 / 75.2 / 75.3 | 43.9 / 43.8 / 43.9 | 77.4 / 77.2 / 77.3 |
| 2048x1536x2048 | 85.6 / 85.4 / 85.6 | 84.3 / 84.0 / 84.2 | 77.5 / 77.3 / 77.4 | 46.3 / 46.1 / 46.2 | 79.2 / 79.0 / 79.1 |
| 2048x2048x768 | 85.4 / 85.2 / 85.3 | 84.8 / 84.5 / 84.7 | 76.8 / 76.6 / 76.8 | 46.3 / 46.1 / 46.2 | 79.5 / 79.2 / 79.4 |
| 256x1536x2048 | 86.0 / 85.7 / 85.9 | 84.7 / 84.5 / 84.6 | 76.8 / 76.6 / 76.8 | 46.3 / 46.1 / 46.2 | 79.5 / 79.3 / 79.4 |
| 256x2048x768 | 85.4 / 85.2 / 85.3 | 84.7 / 84.4 / 84.6 | 76.9 / 76.7 / 76.8 | 46.3 / 46.1 / 46.3 | 79.7 / 79.4 / 79.6 |
| 32x1536x2048 | 85.2 / 85.0 / 85.1 | 84.6 / 84.3 / 84.5 | 77.0 / 76.8 / 77.0 | 46.6 / 46.4 / 46.5 | 79.9 / 79.6 / 79.8 |
| 32x2048x768 | 85.7 / 85.4 / 85.6 | 84.7 / 84.5 / 84.7 | 76.8 / 76.6 / 76.8 | 46.3 / 46.1 / 46.2 | 79.3 / 79.1 / 79.2 |
| 4x1536x2048 | 85.8 / 85.5 / 85.7 | 85.4 / 85.1 / 85.3 | 76.9 / 76.7 / 76.8 | 46.4 / 46.2 / 46.3 | 79.6 / 79.3 / 79.5 |
| 4x2048x768 | 86.0 / 85.7 / 85.9 | 85.0 / 84.8 / 84.9 | 77.1 / 76.8 / 77.0 | 46.2 / 46.1 / 46.2 | 79.0 / 78.8 / 78.9 |

Kernel names per path (union over shapes):

- `det`: `nvjet_tst_128x192_64x5_2x1_v_bz_coopB_NTN`, `nvjet_tst_96x128_64x6_2x1_v_bz_NTN`, `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1::Params)`
- `det_cached`: `nvjet_tst_128x192_64x5_2x1_v_bz_coopB_NTN`, `nvjet_tst_96x128_64x6_2x1_v_bz_NTN`, `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1::Params)`
- `lt_cached`: `nvjet_tst_128x192_64x5_2x1_v_bz_coopB_NTN`, `nvjet_tst_96x128_64x6_2x1_v_bz_NTN`, `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1::Params)`
- `mm`: `nvjet_tst_128x192_64x5_2x1_v_bz_coopB_NTN`, `nvjet_tst_96x128_64x6_2x1_v_bz_NTN`, `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1::Params)`
- `mm_lt`: `nvjet_tst_128x192_64x5_2x1_v_bz_coopB_NTN`, `nvjet_tst_96x128_64x6_2x1_v_bz_NTN`, `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1::Params)`

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det_cached` bits equal to `det`: 10 / 10 shapes
- `det` bits equal to `mm_lt`: 10 / 10 shapes

## Notes

- No `.pt` in this folder (`pt-found.txt`: empty).
- The logs' only warning line is torch's `preferred_blas_library is an experimental feature` UserWarning.
