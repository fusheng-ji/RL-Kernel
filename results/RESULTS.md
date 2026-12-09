# #872 T25 P3a round 2: overhead source and the cached-algorithm cuBLASLt path on H100 (handoff `c2dd7320a`, code `1df420bf6`)

One node, 2 GPUs (one Slurm step, limit 45 min). Times CET, 2026-12-09: T0 21:08-21:10, H12 21:10-21:11, H34 21:11-21:11, H5 21:11-21:11.

T0: `env.txt` ends with `True True True`; `tests.txt`: 49 passed in 6.28s (pytest exit=0).

`rc.txt`:

```
T0 exit=0
H2 exit=0
H1 exit=0
H4 exit=0
H3 exit=0
H5 exit=0
```

## H1, H2: per-path timing

### H1, contract env (`H1/bench-contract.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|
| 1x1536x2048 | 84.9 / 84.7 / 84.9 | 77.1 / 76.9 / 77.0 | 46.6 / 46.4 / 46.6 | 82.4 / 82.2 / 82.4 |
| 1x2048x768 | 85.2 / 85.0 / 85.1 | 77.1 / 76.9 / 77.1 | 51.1 / 50.9 / 51.0 | 82.2 / 81.9 / 82.1 |
| 2048x1536x2048 | 85.1 / 84.8 / 85.0 | 77.2 / 77.0 / 77.2 | 48.8 / 48.6 / 48.8 | 82.0 / 81.8 / 81.9 |
| 2048x2048x768 | 84.9 / 84.7 / 84.8 | 77.1 / 76.9 / 77.1 | 52.0 / 51.8 / 51.9 | 82.7 / 82.4 / 82.6 |
| 256x1536x2048 | 85.6 / 85.4 / 85.5 | 77.7 / 77.5 / 77.6 | 49.3 / 49.1 / 49.2 | 81.7 / 81.5 / 81.6 |
| 256x2048x768 | 85.6 / 85.4 / 85.5 | 77.4 / 77.2 / 77.3 | 49.4 / 49.2 / 49.3 | 81.6 / 81.4 / 81.5 |
| 32x1536x2048 | 85.5 / 85.2 / 85.4 | 77.6 / 77.4 / 77.5 | 49.8 / 49.6 / 49.7 | 82.4 / 82.2 / 82.3 |
| 32x2048x768 | 86.3 / 86.1 / 86.2 | 76.8 / 76.6 / 76.7 | 49.4 / 49.2 / 49.4 | 81.5 / 81.3 / 81.4 |
| 4x1536x2048 | 85.5 / 85.3 / 85.4 | 76.8 / 76.6 / 76.7 | 51.8 / 51.5 / 51.7 | 81.8 / 81.6 / 81.7 |
| 4x2048x768 | 85.7 / 85.5 / 85.6 | 76.3 / 76.1 / 76.3 | 49.3 / 49.1 / 49.3 | 81.3 / 81.1 / 81.3 |

Kernel names per path (union over shapes):

- `det`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `lt_cached`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `mm`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `mm_lt`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det` bits equal to `mm_lt`: 10 / 10 shapes

### H2, default env (`H2/bench-default.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": null, "CUBLAS_WORKSPACE_CONFIG": null, "RL_KERNEL_DET_GEMM_BACKEND": null, "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "torch": "2.10.0+cu129"}`

| shape | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|
| 1x1536x2048 | 15.0 / 14.9 / 15.0 | 14.8 / 14.7 / 14.8 | 19.3 / 19.1 / 19.2 |
| 1x2048x768 | 15.1 / 15.0 / 15.1 | 17.3 / 17.1 / 17.2 | 19.5 / 19.4 / 19.5 |
| 2048x1536x2048 | 19.7 / 15.0 / 19.7 | 19.0 / 17.1 / 19.0 | 19.5 / 19.1 / 19.4 |
| 2048x2048x768 | 15.3 / 15.2 / 15.3 | 17.4 / 17.3 / 17.4 | 19.1 / 18.9 / 19.0 |
| 256x1536x2048 | 15.2 / 15.0 / 15.1 | 17.4 / 17.2 / 17.3 | 19.3 / 19.1 / 19.2 |
| 256x2048x768 | 15.1 / 15.0 / 15.1 | 17.4 / 17.3 / 17.4 | 19.3 / 19.1 / 19.2 |
| 32x1536x2048 | 15.2 / 15.1 / 15.1 | 17.4 / 17.3 / 17.4 | 19.5 / 19.3 / 19.4 |
| 32x2048x768 | 15.2 / 15.1 / 15.2 | 17.4 / 17.2 / 17.3 | 19.5 / 19.4 / 19.5 |
| 4x1536x2048 | 16.8 / 16.7 / 16.8 | 17.2 / 17.1 / 17.2 | 19.3 / 19.2 / 19.3 |
| 4x2048x768 | 15.1 / 15.0 / 15.1 | 17.4 / 17.2 / 17.3 | 19.6 / 19.5 / 19.6 |

Kernel names per path (union over shapes):

- `lt_cached`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `mm`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`
- `mm_lt`: `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT`, `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, `nvjet_tst_48x64_64x15_2x1_v_bz_TNN`, `nvjet_tst_64x16_64x16_4x2_h_bz_TNT`, `nvjet_tst_64x64_64x13_2x1_v_bz_TNT`, `nvjet_tst_64x8_64x16_4x1_v_bz_TNT`

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes

## H3, H4, H5: verdicts

| Stage | backend | `pass` | `gated` | `appended_to_batch.expert_outputs` | `appended_to_batch.ordered_combine` | `reversed_in_large_batch.expert_outputs` | `reversed_in_large_batch.ordered_combine` | `run_to_run` |
|---|---|---|---|---|---|---|---|---|
| H3 | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | true | true | true | true | true | true | true |
| H4 | `-` | null | false | true | true | true | true | true |
| H5 | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | true | true | true | true | true | true | true |

H5 route line: `[RL-Kernel][route] mode=strict module=gemm requested=cublaslt_nosplitk actual=rlkernel.det_gemm.cublaslt_nosplitk.v1 fallback=false lt_cache=on`

`cross_backend` of H5 against `det.pt`:

| part | bitwise | mismatched_elements | elements | max_ulp | max_abs |
|---|---|---|---|---|---|
| batch | true | 0 | 67108864 | 0 | 0.0 |
| probe | true | 0 | 1048576 | 0 | 0.0 |

## `timing_ms` medians (ms) per token count, next to round 2

| | 1 | 16 | 64 | 256 | 1024 | 8192 | 32768 |
|---|---|---|---|---|---|---|---|
| H3 det | 3.080 | 25.408 | 43.051 | 43.286 | 43.453 | 44.921 | 50.805 |
| H5 det, lt cache | 2.848 | 28.804 | 39.308 | 39.693 | 39.954 | 41.340 | 46.661 |
| H4 torch, contract env | 1.869 | 18.074 | 30.522 | 30.772 | 30.889 | 32.392 | 37.977 |
| det (round 2) | 3.3 | 33.3 | 45.7 | 46.1 | 46.3 | 47.8 | 53.6 |
| torch (round 2) | 1.6 | 14.7 | 19.9 | 20.1 | 20.4 | 22.0 | 27.7 |

## Notes

- No `.pt` in this folder; the dump used for the cross-backend check was deleted after its last reader.
- The logs' only warning line is torch's `preferred_blas_library is an experimental feature` UserWarning.
