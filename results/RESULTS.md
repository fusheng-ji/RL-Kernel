# #872 T25 router: strict router logits across batch sizes on SM90 (handoff `de2d8d9f7`)

One node (8q node-a), 1 H100, 2026-12-10 CET: R1 00:56 in the P4 vLLM env (areal bundle), R2 00:57-00:58 in the Miles image (`miles-inkling2-mini.sqsh`, README's container step). `<RLK>` = a fresh `git clone` of the branch at `de2d8d9f7`, nothing built, clean before and after (`status-before.txt`, `status-after.txt`). Steps named `exp`, 1 GPU each, `stage.sh` as in the README.

## Gates

### R1

`env.txt`:

```
HEAD de2d8d9f7fadd4f7b070d95f289cb2bbfed826f5
HEAD:rl_engine 7706e3d462178eb6a04e19d7a7e77fbf7ae9d67f
HEAD:tests 424394e05de7a3fc93f68e8913552ac7d1c58e38
HEAD:scripts 7e99f643f55452c8f6ee56789d037cd82fbcdc27
status []
2.10.0+cu129 12.9 3.6.0 NVIDIA H100 1
```

`exits.txt`:

```
repro exit=1
tests exit=0
probe exit=0
```

`tests.txt`: `12 passed in 7.17s`

### R2

`env.txt`:

```
HEAD de2d8d9f7fadd4f7b070d95f289cb2bbfed826f5
HEAD:rl_engine 7706e3d462178eb6a04e19d7a7e77fbf7ae9d67f
HEAD:tests 424394e05de7a3fc93f68e8913552ac7d1c58e38
HEAD:scripts 7e99f643f55452c8f6ee56789d037cd82fbcdc27
status []
2.14.1+cu130 13.0 3.8.0 NVIDIA H100 1
```

`exits.txt`:

```
repro exit=1
tests exit=0
probe exit=0
```

`tests.txt`: `12 passed in 6.23s`

| stage | env.txt ids, status, H100 | tests 12 passed | summary triton_kahan and mm_lt_chunk1024 true, 5 shapes | rms triton_kahan < 2e-7, mm_lt_chunk1024 < 2e-6 |
|---|---|---|---|---|
| R1 | true | true | true | true |
| R2 | true | true | true | true |

R1 `repro.txt`: `1 failed, 19 deselected in 4.56s` (expected: the P4 T0 failure again). R2 `repro.txt` (recorded): `1 failed, 19 deselected in 3.62s`.

## R1 summary (row-invariant per shape x projection)

| shape | `mm` | `mm_lt` | `mm_lt_chunk1024` | `triton_det` | `triton_kahan` |
|---|---|---|---|---|---|
| `deepseek_v3_7168x256` | false | false | true | true | true |
| `qwen3_235b_4096x128` | false | false | true | true | true |
| `qwen3_30b_a3b_2048x128` | false | false | true | true | true |
| `qwen3_next_2048x512` | false | false | true | true | true |
| `unit_test_64x8` | false | false | true | true | true |

## R2 summary (row-invariant per shape x projection)

| shape | `mm` | `mm_lt` | `mm_lt_chunk1024` | `triton_det` | `triton_kahan` |
|---|---|---|---|---|---|
| `deepseek_v3_7168x256` | false | false | true | true | true |
| `qwen3_235b_4096x128` | false | false | true | true | true |
| `qwen3_30b_a3b_2048x128` | false | false | true | true | true |
| `qwen3_next_2048x512` | false | false | true | true | true |
| `unit_test_64x8` | false | false | true | true | true |

## R1: `mm_lt` (current D13 path) per shape

- `deepseek_v3_7168x256`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 27392; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x128x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `qwen3_235b_4096x128`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 25600; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `qwen3_30b_a3b_2048x128`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 5632; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `qwen3_next_2048x512`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 4480; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `unit_test_64x8`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 8; max `gates_rows_differ` 12; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`

## R2: `mm_lt` (current D13 path) per shape

- `deepseek_v3_7168x256`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 27392; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x128x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `qwen3_235b_4096x128`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 25600; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `qwen3_30b_a3b_2048x128`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 5632; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `qwen3_next_2048x512`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 4480; max `gates_rows_differ` 16; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
- `unit_test_64x8`: batches with logit diffs 1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384; max `logits_max_ulp` 8; max `gates_rows_differ` 12; `routes_rows_differ` none.
  - kernels alone: `unrolled_elementwise_kernel`, `gemmSN_TN_kernel`
  - batch 1: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 16: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 1000: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`
  - batch 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize32x32x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, `unrolled_elementwise_kernel`

## R1: accuracy and time per projection

| shape | projection | rms_rel_err_vs_fp64 | max_rel_err_vs_fp64 | ms |
|---|---|---|---|---|
| `deepseek_v3_7168x256` | `mm` | 1.51e-07 | 0.00112 | 16 rows 0.1645, 8192 rows 0.8236 |
| `deepseek_v3_7168x256` | `mm_lt` | 1.28e-07 | 0.00107 | 16 rows 0.1638, 8192 rows 0.824 |
| `deepseek_v3_7168x256` | `mm_lt_chunk1024` | 9.06e-07 | 0.00128 | 16 rows 0.3879, 8192 rows 2.007 |
| `deepseek_v3_7168x256` | `triton_det` | 9.06e-07 | 0.00128 | 16 rows 0.3112, 8192 rows 0.8532 |
| `deepseek_v3_7168x256` | `triton_kahan` | 5.34e-08 | 0.00032 | 16 rows 0.7438, 8192 rows 2.495 |
| `qwen3_235b_4096x128` | `mm` | 1.4e-07 | 0.000178 | 16 rows 0.1576, 8192 rows 0.3814 |
| `qwen3_235b_4096x128` | `mm_lt` | 1.12e-07 | 0.000525 | 16 rows 0.1433, 8192 rows 0.3821 |
| `qwen3_235b_4096x128` | `mm_lt_chunk1024` | 6.31e-07 | 0.00218 | 16 rows 0.2653, 8192 rows 1.138 |
| `qwen3_235b_4096x128` | `triton_det` | 6.31e-07 | 0.00218 | 16 rows 0.2035, 8192 rows 0.3184 |
| `qwen3_235b_4096x128` | `triton_kahan` | 5.37e-08 | 3.8e-05 | 16 rows 0.4386, 8192 rows 0.7404 |
| `qwen3_30b_a3b_2048x128` | `mm` | 1.21e-07 | 0.000209 | 16 rows 0.1551, 8192 rows 0.2227 |
| `qwen3_30b_a3b_2048x128` | `mm_lt` | 9.71e-08 | 0.000185 | 16 rows 0.1353, 8192 rows 0.2581 |
| `qwen3_30b_a3b_2048x128` | `mm_lt_chunk1024` | 3.89e-07 | 0.000389 | 16 rows 0.2227, 8192 rows 0.8459 |
| `qwen3_30b_a3b_2048x128` | `triton_det` | 3.89e-07 | 0.000389 | 16 rows 0.1301, 8192 rows 0.1853 |
| `qwen3_30b_a3b_2048x128` | `triton_kahan` | 5.27e-08 | 0.000101 | 16 rows 0.2345, 8192 rows 0.3867 |
| `qwen3_next_2048x512` | `mm` | 1.19e-07 | 0.000311 | 16 rows 0.1617, 8192 rows 0.4433 |
| `qwen3_next_2048x512` | `mm_lt` | 9.78e-08 | 0.000167 | 16 rows 0.1337, 8192 rows 0.4788 |
| `qwen3_next_2048x512` | `mm_lt_chunk1024` | 3.79e-07 | 0.00027 | 16 rows 0.2478, 8192 rows 0.8707 |
| `qwen3_next_2048x512` | `triton_det` | 3.79e-07 | 0.00027 | 16 rows 0.1299, 8192 rows 0.5013 |
| `qwen3_next_2048x512` | `triton_kahan` | 5.19e-08 | 5.43e-05 | 16 rows 0.2362, 8192 rows 1.394 |
| `unit_test_64x8` | `mm` | 3.43e-08 | 1.34e-07 | 16 rows 0.09795, 8192 rows 0.1139 |
| `unit_test_64x8` | `mm_lt` | 3.43e-08 | 1.34e-07 | 16 rows 0.1359, 8192 rows 0.1491 |
| `unit_test_64x8` | `mm_lt_chunk1024` | 4.96e-08 | 8.09e-07 | 16 rows 0.2075, 8192 rows 0.8148 |
| `unit_test_64x8` | `triton_det` | 4.96e-08 | 8.09e-07 | 16 rows 0.06467, 8192 rows 0.06528 |
| `unit_test_64x8` | `triton_kahan` | 4.56e-08 | 5.88e-07 | 16 rows 0.0416, 8192 rows 0.04131 |

## R2: accuracy and time per projection

| shape | projection | rms_rel_err_vs_fp64 | max_rel_err_vs_fp64 | ms |
|---|---|---|---|---|
| `deepseek_v3_7168x256` | `mm` | 1.51e-07 | 0.00112 | 16 rows 0.1232, 8192 rows 0.8224 |
| `deepseek_v3_7168x256` | `mm_lt` | 1.28e-07 | 0.00107 | 16 rows 0.09344, 8192 rows 0.8224 |
| `deepseek_v3_7168x256` | `mm_lt_chunk1024` | 9.06e-07 | 0.00128 | 16 rows 0.3074, 8192 rows 2.002 |
| `deepseek_v3_7168x256` | `triton_det` | 9.06e-07 | 0.00128 | 16 rows 0.3057, 8192 rows 0.8501 |
| `deepseek_v3_7168x256` | `triton_kahan` | 5.34e-08 | 0.00032 | 16 rows 0.7571, 8192 rows 2.623 |
| `qwen3_235b_4096x128` | `mm` | 1.4e-07 | 0.000178 | 16 rows 0.1178, 8192 rows 0.3793 |
| `qwen3_235b_4096x128` | `mm_lt` | 1.12e-07 | 0.000525 | 16 rows 0.0744, 8192 rows 0.3807 |
| `qwen3_235b_4096x128` | `mm_lt_chunk1024` | 6.31e-07 | 0.00218 | 16 rows 0.1842, 8192 rows 1.134 |
| `qwen3_235b_4096x128` | `triton_det` | 6.31e-07 | 0.00218 | 16 rows 0.1996, 8192 rows 0.3103 |
| `qwen3_235b_4096x128` | `triton_kahan` | 5.37e-08 | 3.8e-05 | 16 rows 0.4483, 8192 rows 0.7808 |
| `qwen3_30b_a3b_2048x128` | `mm` | 1.21e-07 | 0.000209 | 16 rows 0.1147, 8192 rows 0.2053 |
| `qwen3_30b_a3b_2048x128` | `mm_lt` | 9.71e-08 | 0.000185 | 16 rows 0.06115, 8192 rows 0.2053 |
| `qwen3_30b_a3b_2048x128` | `mm_lt_chunk1024` | 3.89e-07 | 0.000389 | 16 rows 0.143, 8192 rows 0.604 |
| `qwen3_30b_a3b_2048x128` | `triton_det` | 3.89e-07 | 0.000389 | 16 rows 0.1294, 8192 rows 0.1845 |
| `qwen3_30b_a3b_2048x128` | `triton_kahan` | 5.27e-08 | 0.000101 | 16 rows 0.2408, 8192 rows 0.4066 |
| `qwen3_next_2048x512` | `mm` | 1.19e-07 | 0.000311 | 16 rows 0.1209, 8192 rows 0.4263 |
| `qwen3_next_2048x512` | `mm_lt` | 9.78e-08 | 0.000167 | 16 rows 0.06262, 8192 rows 0.4268 |
| `qwen3_next_2048x512` | `mm_lt_chunk1024` | 3.79e-07 | 0.00027 | 16 rows 0.1686, 8192 rows 0.7842 |
| `qwen3_next_2048x512` | `triton_det` | 3.79e-07 | 0.00027 | 16 rows 0.131, 8192 rows 0.5005 |
| `qwen3_next_2048x512` | `triton_kahan` | 5.19e-08 | 5.43e-05 | 16 rows 0.2413, 8192 rows 1.477 |
| `unit_test_64x8` | `mm` | 3.43e-08 | 1.34e-07 | 16 rows 0.05856, 8192 rows 0.07024 |
| `unit_test_64x8` | `mm_lt` | 3.43e-08 | 1.34e-07 | 16 rows 0.06006, 8192 rows 0.07379 |
| `unit_test_64x8` | `mm_lt_chunk1024` | 4.96e-08 | 8.09e-07 | 16 rows 0.1268, 8192 rows 0.2744 |
| `unit_test_64x8` | `triton_det` | 4.96e-08 | 8.09e-07 | 16 rows 0.07046, 8192 rows 0.0687 |
| `unit_test_64x8` | `triton_kahan` | 4.56e-08 | 5.88e-07 | 16 rows 0.04182, 8192 rows 0.0416 |

## R2 `compare` (R2 torch 2.14.1+cu130, Triton 3.8.0 vs R1 torch 2.10.0+cu129, Triton 3.6.0)

`equal_digests`:

| shape | `mm` | `mm_lt` | `mm_lt_chunk1024` | `triton_det` | `triton_kahan` |
|---|---|---|---|---|---|
| `deepseek_v3_7168x256` | true | true | true | true | true |
| `qwen3_235b_4096x128` | true | true | true | true | true |
| `qwen3_30b_a3b_2048x128` | true | true | true | true | true |
| `qwen3_next_2048x512` | true | true | true | true | true |
| `unit_test_64x8` | true | true | true | true | true |

## Notes

- `<OUT>/R*/tmp` and `triton` are removed by `stage.sh` itself. Full kernel names are in each `rowinv.json`.

