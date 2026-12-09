# #872 T25 G7 probe round 2 on H100 (handoff `2227be1d5`, code `ee9f1aa37`)

One node, GPUs 0-2 (GPU 3 left free), environment as round 1. Times CET, 2026-12-09: T0 18:34-18:36, A1 || A2 18:36-18:37, B1 || B2 || B3 18:37-18:38. No stage ran out of memory, so no `<stage>b` rerun; B1 not skipped. `A1/cublaslt.pt` deleted after B1-B3 (no `.pt` here).

T0: `env.txt` ends with `True True` (`_C` from `<RLK>`, `det_gemm_sm90_compiled` True); `tests.txt`: 30 passed.

## Verdict and checks

| Stage | Backend id | `verdict.pass` | `verdict.detected` | `appended_to_batch.expert_outputs` | `appended_to_batch.ordered_combine` | `reversed_in_large_batch.expert_outputs` | `reversed_in_large_batch.ordered_combine` | `run_to_run` |
|---|---|---|---|---|---|---|---|---|
| A1 | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | true | - | true | true | true | true | true |
| A2 | - | true | true | false | false | false | false | true |
| B1 | `rlkernel.det_gemm.sm90.v1` | true | - | true | true | true | true | true |
| B2 | - | null | - | true | true | true | true | true |
| B3 | - | null | - | true | true | true | true | true |

## `timing_ms` medians (ms) per token count

| Stage | 1 | 16 | 64 | 256 | 1024 | 8192 | 32768 |
|---|---|---|---|---|---|---|---|
| A1 | 3.280 | 33.325 | 45.700 | 46.147 | 46.286 | 47.834 | 53.571 |
| A2 | - | - | - | - | 47.769 | - | - |
| B1 | - | - | - | - | 377.880 | - | - |
| B2 | 2.780 | 2.292 | 2.449 | 4.675 | 5.647 | 8.490 | 18.736 |
| B3 | 1.637 | 14.688 | 19.944 | 20.136 | 20.390 | 21.981 | 27.704 |

## `cross_backend` against A1's dump (`cublaslt_nosplitk`)

| Stage | batch `bitwise` | batch `mismatched_elements` | batch `max_ulp` | probe `bitwise` | probe `mismatched_elements` | probe `max_ulp` |
|---|---|---|---|---|---|---|
| B1 | false | 54,156,312 of 67,108,864 | 30899 | false | 847,146 of 1,048,576 | 30814 |
| B2 | false | 37,427,701 of 67,108,864 | 30493 | false | 585,463 of 1,048,576 | 30308 |
| B3 | true | 0 of 67,108,864 | 0 | true | 0 of 1,048,576 | 0 |

## `router_check` (A1 under the `cublaslt_nosplitk` environment, B2 under default cuBLAS)

| Stage | Logits | Candidate | `route_set_mismatch_tokens` | `slot_order_mismatch_tokens` | `gates_route_matched.bitwise` (max_ulp) |
|---|---|---|---|---|---|
| A1 | continuous | torch_topk | 0 of 4096 | 0 of 4096 | false (4) |
| A1 | continuous | vllm_fused_topk | 0 of 4096 | 0 of 4096 | false (5) |
| A1 | tie_heavy | torch_topk | 0 of 4096 | 4096 of 4096 | false (3) |
| A1 | tie_heavy | vllm_fused_topk | 0 of 4096 | 0 of 4096 | false (4) |
| B2 | continuous | torch_topk | 0 of 4096 | 0 of 4096 | false (4) |
| B2 | continuous | vllm_fused_topk | 0 of 4096 | 0 of 4096 | false (4) |
| B2 | tie_heavy | torch_topk | 0 of 4096 | 4096 of 4096 | false (3) |
| B2 | tie_heavy | vllm_fused_topk | 0 of 4096 | 0 of 4096 | false (4) |

| Stage | `router_gemm_row_invariance_fp32.bitwise` | `router_gemm_row_invariance_bf16.bitwise` |
|---|---|---|
| A1 | true | true |
| B2 | false | true |

`vllm_fused_topk` available in A1 and B2.
