# #872 task 25: strict MoE layer cost on H100 (handoff `a562a2537`)

- Node: node-a, one H100 (card 0 of the node; another task used a different card at the same time). One step, 2026-12-10 18:09-18:11 UTC (19:09-19:11 CET).
- Env (`env.txt`): torch 2.10.0+cu129, CUDA 12.9, Triton 3.6.0, vLLM 0.19.1 (the P4 vLLM env); fresh clone at `a562a2537`, `status []` before and after.
- Exits (`exits.txt`): `L1 exit=0`, `L2 exit=0`.
- L1 `arms`: strict ok, vllm ok, torch ok; no `strict_error`; `provenance.router_contract` = `sm90_cublaslt_fixed_chunk`.

## L1, contract env (`CUBLAS_WORKSPACE_CONFIG=:16:8`, `CUBLASLT_WORKSPACE_SIZE=1`), ms

| tokens | strict fwd | strict fwd+bwd | strict split router / route / experts / combine | vllm fwd | torch fwd | torch fwd+bwd |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 0.987 | 3.443 | 0.211 / 0.139 / 0.406 / 0.105 | 0.255 | 15.754 | 300.851 |
| 64 | 1.031 | 4.107 | 0.211 / 0.144 / 0.709 / 0.108 | 0.595 | 48.505 | 346.402 |
| 1024 | 1.416 | 6.600 | 0.212 / 0.146 / 1.061 / 0.220 | 0.734 | 53.044 | 354.138 |
| 8192 | 5.478 | 24.537 | 0.774 / 0.145 / 2.930 / 1.846 | 1.747 | 52.676 | 361.622 |
| 32768 | 20.113 | 88.026 | 2.695 / 0.282 / 10.197 / 7.223 | 6.353 | 55.138 | 409.230 |

## L2, default env (`--skip-strict`), ms

| tokens | vllm fwd | torch fwd | torch fwd+bwd |
|---:|---:|---:|---:|
| 1 | 0.266 | 14.686 | 299.371 |
| 64 | 0.595 | 28.613 | 349.114 |
| 1024 | 0.733 | 32.560 | 326.912 |
| 8192 | 1.758 | 32.488 | 336.840 |
| 32768 | 6.257 | 34.829 | 381.310 |
