# #872 T25 P3b: grouped MoE GEMM vs the per-expert det loop on H100 (handoff `2802711b5`, code `508737a2a`)

One node, 2 GPUs (one Slurm step, limit 45 min). Times CET, 2026-12-09: T0 21:12-21:15, H12 21:15-21:15, H34 21:15-21:17.

T0: `env.txt` ends with `True True`; `tests.txt`: 17 passed in 6.48s (pytest exit=0).

`rc.txt`:

```
T0 exit=0
H2 exit=0
H1 exit=0
H3 exit=0
H4 exit=0
```

## H1, H2, H3: verdicts and checks

| Stage | backend | `pass` | `detected` | `gated` | `appended_to_batch.expert_outputs` | `appended_to_batch.ordered_combine` | `reversed_in_large_batch.expert_outputs` | `reversed_in_large_batch.ordered_combine` | `run_to_run` |
|---|---|---|---|---|---|---|---|---|---|
| H1 | `rlkernel.moe_grouped_gemm.torch_grouped_mm.v1` | true | null | true | true | true | true | true | true |
| H2 | `-` | true | true | true | false | false | false | false | true |
| H3 | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | true | null | true | true | true | true | true | true |

`cross_backend` of H3 against `grouped.pt`:

| part | bitwise | mismatched_elements | elements | max_ulp | max_abs |
|---|---|---|---|---|---|
| batch | true | 0 | 67108864 | 0 | 0.0 |
| probe | true | 0 | 1048576 | 0 | 0.0 |

## `timing_ms` medians (ms) per token count, next to round 2

| | 1 | 16 | 64 | 256 | 1024 | 8192 | 32768 |
|---|---|---|---|---|---|---|---|
| H1 grouped | 0.451 | 0.739 | 0.910 | 0.997 | 1.418 | 5.266 | 18.817 |
| H3 det | 2.943 | 31.435 | 42.792 | 54.142 | 43.035 | 44.798 | 50.639 |
| det (round 2) | 3.3 | 33.3 | 45.7 | 46.1 | 46.3 | 47.8 | 53.6 |
| torch (round 2) | 1.6 | 14.7 | 19.9 | 20.1 | 20.4 | 22.0 | 27.7 |

## H4 bench (ms, fwd / fwd+bwd)

Environment: `{"RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk", "capability": [9, 0], "gpu": "NVIDIA H100", "shape": {"ffn": 768, "hidden": 2048, "num_experts": 128, "top_k": 8}, "torch": "2.10.0+cu129"}`

| tokens | grouped | loop_det | loop_torch | out / dx / dw13 / dw2 bits equal across paths |
|---|---|---|---|---|
| 64 | 0.69 / 1.97 | 25.56 / 77.47 | 12.78 / 42.30 | true / true / true / true |
| 1024 | 0.88 / 2.64 | 25.64 / 77.92 | 13.04 / 42.53 | true / true / true / true |
| 8192 | 2.29 / 6.53 | 25.59 / 77.88 | 13.13 / 42.86 | true / true / true / true |
| 32768 | 7.72 / 22.01 | 26.51 / 78.59 | 13.90 / 43.67 | true / true / true / true |

## Notes

- No `.pt` in this folder; the dump used for the cross-backend check was deleted after its last reader (`pt-found.txt`: empty).
- The logs' only warning line is torch's `preferred_blas_library is an experimental feature` UserWarning.
