# #872 T25 P4: strict MoE layer + vLLM 0.19.1 binding, and the P3a own-handle fix, on H100 (handoff `fadd7a0b0`, code `1b414ab0b`)

One node (8q node-a), GPUs 0 and 1 of 4, one Slurm step (limit 60 min), nothing else on the node. Times CET, 2026-12-10: T0 00:03-00:06, P12 00:06-00:08, P3O1 00:08-00:10, O2 00:10-00:10.

## T0

- `env.txt` line 1 ends with `True True True` (torch `2.10.0+cu129`); line 2: vLLM `0.19.1`, transformers `5.7.0`.
- `tests.txt`: 1 failed, 46 passed, 1 deselected in 25.80s (expected 47 passed, 1 deselected).
  - `FAILED tests/backends/cuda/test_strict_moe.py::test_layer_rows_do_not_depend_on_the_batch`
    The failing assertion is `_same(batch.router_logits[1000:], alone.router_logits)` (16 probe rows alone vs the same rows after 1,000 other rows); the line before it, `torch.equal(batch.topk_ids[1000:], alone.topk_ids)`, held. Log in `T0/tests.txt`. Per the README fallback, P1-O2 ran.
- `tests-autograd.txt` (T0b): 1 passed, 27 deselected, 1 warning in 5.95s.
- `_C.__file__` inside `<RLK>` before every stage (`cfile.txt`): T0 True, P1-P2 True, P3-O1 True, O2 True.

`rc.txt`:

```
T0 exit=0
T0b exit=0
make exit=0
P1 exit=0
P2 exit=0
O1 fwd exit=0
O1 dgrad exit=0
O1 wgrad exit=0
O2 exit=0
```

## P1 (eager, contract env), P2 (compiled + CUDA graphs, contract env)

| | `pass` | `bound_ok` | `generated_ok` | `recompute_ok` |
|---|---|---|---|---|
| P1 | true | true | true | true |
| P2 | true | true | true | - |

P1 `provenance`: `{"activation": "swiglu.fp32", "backend": "rlkernel.moe_strict.v1", "bound_layers": 2, "combine": "contracts.moe_hybrid.reference_combine", "expert_gemm": "rlkernel.moe_grouped_gemm.torch_grouped_mm.v1", "fallback": false, "interface": "vllm.model_executor.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward", "operator": "rlkernel.moe_strict.v1", "route": "contracts.moe_hybrid.reference_route", "router_contract": "sm90_cublaslt", "router_projection": "fp32_mm.cublaslt_contract", "vllm_moe_backend": "TRITON"}`

P1 training recompute per layer:

| layer | calls | bitwise | max_abs |
|---|---|---|---|
| `model.layers.0.mlp` | 16 | true | 0.0 |
| `model.layers.1.mlp` | 16 | true | 0.0 |

P2 tokens equal to P1's: 2 of 4 prompts (recorded, not gated).

## P3 (eager, without the contract env: must refuse)

- P3 exit=1; `pass` false; error: `RuntimeError: strict MoE router projection requires CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 before the process starts`

## O1: per-call benchmark (`RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk`, contract env)

Next to P3a round 3: `mm_lt` ~79, `lt_cached` ~77, `det` ~82-86, `det_cached` ~80-85 µs.

### fwd (`O1/bench-fwd.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_det_cached": "_BlasBackend.Cublaslt", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "op": "fwd", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | det_cached wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|---|
| 1x1536x2048 | 86.2 / 85.9 / 86.1 | 18.9 / 18.8 / 18.8 | 12.8 / 12.7 / 12.8 | 43.6 / 43.4 / 43.5 | 79.5 / 79.2 / 79.4 |
| 1x2048x768 | 87.2 / 87.0 / 87.1 | 19.1 / 19.0 / 19.1 | 13.0 / 12.9 / 13.0 | 46.5 / 46.3 / 46.5 | 79.8 / 79.5 / 79.7 |
| 2048x1536x2048 | 86.4 / 86.1 / 86.3 | 19.3 / 19.0 / 19.2 | 19.1 / 12.8 / 19.1 | 46.3 / 46.1 / 46.3 | 79.8 / 79.6 / 79.8 |
| 2048x2048x768 | 87.0 / 86.8 / 87.0 | 19.2 / 19.1 / 19.2 | 13.1 / 13.0 / 13.1 | 46.8 / 46.6 / 46.7 | 80.4 / 80.1 / 80.3 |
| 256x1536x2048 | 86.6 / 86.3 / 86.5 | 19.1 / 19.0 / 19.1 | 13.0 / 12.9 / 13.0 | 46.6 / 46.4 / 46.5 | 79.4 / 79.1 / 79.3 |
| 256x2048x768 | 87.4 / 87.1 / 87.3 | 19.2 / 19.1 / 19.1 | 13.0 / 12.9 / 13.0 | 46.6 / 46.4 / 46.5 | 80.2 / 79.9 / 80.1 |
| 32x1536x2048 | 86.3 / 86.1 / 86.2 | 19.4 / 19.2 / 19.3 | 13.0 / 12.9 / 13.0 | 46.7 / 46.5 / 46.6 | 79.7 / 79.4 / 79.6 |
| 32x2048x768 | 86.8 / 86.5 / 86.7 | 19.1 / 19.0 / 19.1 | 13.1 / 12.9 / 13.0 | 47.2 / 47.0 / 47.2 | 79.6 / 79.3 / 79.5 |
| 4x1536x2048 | 86.8 / 86.5 / 86.7 | 19.3 / 19.2 / 19.3 | 13.0 / 12.9 / 13.0 | 46.5 / 46.3 / 46.4 | 79.7 / 79.4 / 79.6 |
| 4x2048x768 | 86.8 / 86.5 / 86.7 | 19.1 / 18.9 / 19.0 | 13.1 / 12.9 / 13.0 | 46.7 / 46.5 / 46.6 | 79.8 / 79.5 / 79.7 |

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det_cached` bits equal to `det`: 10 / 10 shapes
- `det` bits equal to `mm`: 10 / 10 shapes

### dgrad (`O1/bench-dgrad.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_det_cached": "_BlasBackend.Cublaslt", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "op": "dgrad", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | det_cached wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|---|
| 1x1536x2048 | 82.1 / 81.8 / 82.0 | 15.5 / 15.3 / 15.4 | 12.9 / 12.8 / 12.9 | 43.5 / 43.3 / 43.4 | 79.4 / 79.1 / 79.3 |
| 1x2048x768 | 81.6 / 81.3 / 81.5 | 15.5 / 15.4 / 15.4 | 12.9 / 12.7 / 12.8 | 46.6 / 46.3 / 46.5 | 79.7 / 79.5 / 79.7 |
| 2048x1536x2048 | 82.4 / 82.1 / 82.3 | 19.7 / 15.5 / 19.7 | 19.4 / 12.8 / 19.3 | 46.6 / 46.4 / 46.5 | 79.3 / 79.0 / 79.3 |
| 2048x2048x768 | 82.6 / 82.4 / 82.6 | 15.5 / 15.4 / 15.4 | 13.0 / 12.8 / 12.9 | 46.3 / 46.1 / 46.2 | 79.4 / 79.1 / 79.3 |
| 256x1536x2048 | 82.0 / 81.8 / 82.0 | 15.6 / 15.4 / 15.5 | 12.9 / 12.8 / 12.9 | 46.9 / 46.7 / 46.8 | 79.8 / 79.5 / 79.7 |
| 256x2048x768 | 81.9 / 81.7 / 81.9 | 15.4 / 15.3 / 15.3 | 12.9 / 12.8 / 12.9 | 46.6 / 46.4 / 46.6 | 79.3 / 79.0 / 79.2 |
| 32x1536x2048 | 81.7 / 81.4 / 81.6 | 15.6 / 15.4 / 15.5 | 13.0 / 12.9 / 12.9 | 47.4 / 47.2 / 47.4 | 79.5 / 79.2 / 79.4 |
| 32x2048x768 | 82.0 / 81.7 / 81.9 | 15.5 / 15.4 / 15.5 | 13.0 / 12.8 / 12.9 | 46.9 / 46.7 / 46.8 | 79.1 / 78.9 / 79.1 |
| 4x1536x2048 | 82.4 / 82.1 / 82.3 | 15.5 / 15.3 / 15.4 | 12.9 / 12.8 / 12.9 | 46.9 / 46.7 / 46.9 | 79.5 / 79.3 / 79.5 |
| 4x2048x768 | 82.1 / 81.9 / 82.1 | 15.4 / 15.3 / 15.4 | 12.9 / 12.8 / 12.9 | 46.7 / 46.5 / 46.6 | 79.7 / 79.4 / 79.6 |

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det_cached` bits equal to `det`: 10 / 10 shapes
- `det` bits equal to `mm`: 10 / 10 shapes

### wgrad (`O1/bench-wgrad.json`)

Environment: `{"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8", "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "blas_det": "_BlasBackend.Cublas", "blas_det_cached": "_BlasBackend.Cublaslt", "blas_lt_cached": "_BlasBackend.Cublaslt", "blas_mm": "_BlasBackend.Cublas", "blas_mm_lt": "_BlasBackend.Cublaslt", "capability": [9, 0], "gpu": "NVIDIA H100", "op": "wgrad", "torch": "2.10.0+cu129"}`

| shape | det wall / host / gpu (µs) | det_cached wall / host / gpu (µs) | lt_cached wall / host / gpu (µs) | mm wall / host / gpu (µs) | mm_lt wall / host / gpu (µs) |
|---|---|---|---|---|---|
| 1x1536x2048 | 85.2 / 85.0 / 85.2 | 16.7 / 16.6 / 16.6 | 11.1 / 11.0 / 11.0 | 41.8 / 41.6 / 41.7 | 77.6 / 77.3 / 77.5 |
| 1x2048x768 | 84.7 / 84.5 / 84.7 | 16.7 / 16.6 / 16.6 | 11.0 / 10.9 / 11.0 | 44.2 / 44.0 / 44.1 | 77.5 / 77.2 / 77.4 |
| 2048x1536x2048 | 87.2 / 86.9 / 87.1 | 20.0 / 18.7 / 20.0 | 19.1 / 12.6 / 19.1 | 46.4 / 46.2 / 46.3 | 79.5 / 79.2 / 79.4 |
| 2048x2048x768 | 86.6 / 86.4 / 86.5 | 18.6 / 18.4 / 18.5 | 12.8 / 12.6 / 12.7 | 46.6 / 46.3 / 46.5 | 79.1 / 78.9 / 79.1 |
| 256x1536x2048 | 86.5 / 86.2 / 86.4 | 18.6 / 18.5 / 18.6 | 12.9 / 12.8 / 12.8 | 46.9 / 46.6 / 46.8 | 79.6 / 79.3 / 79.5 |
| 256x2048x768 | 87.1 / 86.8 / 87.0 | 18.8 / 18.6 / 18.7 | 12.9 / 12.8 / 12.9 | 46.8 / 46.5 / 46.7 | 79.5 / 79.2 / 79.4 |
| 32x1536x2048 | 87.4 / 87.1 / 87.3 | 18.9 / 18.7 / 18.8 | 12.9 / 12.7 / 12.8 | 46.5 / 46.2 / 46.4 | 80.1 / 79.8 / 80.0 |
| 32x2048x768 | 87.7 / 87.4 / 87.6 | 18.7 / 18.6 / 18.7 | 13.0 / 12.8 / 12.9 | 47.0 / 46.8 / 46.9 | 79.9 / 79.6 / 79.8 |
| 4x1536x2048 | 87.2 / 87.0 / 87.1 | 18.8 / 18.7 / 18.8 | 12.9 / 12.8 / 12.9 | 46.6 / 46.3 / 46.5 | 79.8 / 79.6 / 79.8 |
| 4x2048x768 | 87.6 / 87.3 / 87.5 | 18.8 / 18.7 / 18.8 | 12.9 / 12.7 / 12.8 | 46.5 / 46.3 / 46.4 | 80.0 / 79.8 / 80.0 |

- `lt_cached` bits equal to `mm_lt`: 10 / 10 shapes
- `det_cached` bits equal to `det`: 10 / 10 shapes
- `det` bits equal to `mm`: 10 / 10 shapes

## O2: G7 probe, `det` `cublaslt_nosplitk` with the cache

`verdict`: `pass` true, `gated` true; checks: `appended_to_batch.expert_outputs` true, `appended_to_batch.ordered_combine` true, `reversed_in_large_batch.expert_outputs` true, `reversed_in_large_batch.ordered_combine` true, `run_to_run` true

`timing_ms` medians (ms) per token count:

| | 1 | 16 | 64 | 256 | 1024 | 8192 | 32768 |
|---|---|---|---|---|---|---|---|
| O2 det + cache (P4) | 1.673 | 15.367 | 20.868 | 21.013 | 21.304 | 22.992 | 28.770 |
| H3 det (round 2) | 3.080 | 25.408 | 43.051 | 43.286 | 43.453 | 44.921 | 50.805 |
| H5 det + cache (round 2) | 2.848 | 28.804 | 39.308 | 39.693 | 39.954 | 41.340 | 46.661 |

## Notes

- README "GPU 0 / 1" ran on the node's GPUs 0 / 1 (`CUDA_VISIBLE_DEVICES` 0 / 1); the step held all 4 GPUs of the node, nothing else ran there.
- Node-local `TMPDIR`, `TRITON_CACHE_DIR` and `VLLM_CACHE_ROOT` for this round, removed after it.
- The tiny model directory was deleted after P3. No `.pt` in this folder (`pt-found.txt`: empty).
- `<RLK>` was clean before and after (`status-before.txt`, `status-after.txt`).
