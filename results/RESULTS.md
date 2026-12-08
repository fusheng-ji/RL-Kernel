# T25 (RFC #872 G7 expert-GEMM probe) on H100

Handoff `handoff/h100-rfc872-t25-g7-20261208` at `73b52e387`; `<RLK>` at `d45a293b6` (tracked status empty before and after, `status-before.txt` / `status-after.txt`). node-a of `<JOB_7>`, one GPU per stage, 12-08 20:26-20:32 CET. Environment: the AReaL bundle (torch 2.10.0+cu129, vLLM 0.19.1), nothing installed.

**T0:** build exit 0 with `KERNEL_ALIGN_DET_GEMM_SM90=1`; `env.txt` ends with `True True` (`_C` from `<RLK>`, `det_gemm_sm90_compiled` True); `tests.txt`: 30 passed.

| stage | backend id | `verdict.pass` | `appended_to_batch.expert_outputs` | `appended_to_batch.ordered_combine` | `reversed_in_large_batch.expert_outputs` | `reversed_in_large_batch.ordered_combine` | `run_to_run` | `timing_ms` median 1024 / 8192 / 32768 | `native_train_vs_rollout.first_stage_counts` |
|---|---|---|---|---|---|---|---|---|---|
| T1 | `rlkernel.det_gemm.sm90.v1` | true | true | true | true | true | true | 361.47 / 369.58 / 383.17 | — |
| T2 | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | true | true | true | true | true | true | 41.07 / 47.69 / 53.53 | — |
| T3 | `torch` | null | true | true | true | true | true | 21.52 / 23.05 / 28.71 | combine 0; equal 0; expert 0; gate 986; route 38 |
| T4 | `vllm` | null | true | true | true | true | true | 5.66 / 8.50 / 18.71 | combine 0; equal 0; expert 0; gate 986; route 38 |

T1 and T2 (gated) pass: every check bitwise, no out-of-memory, so no T1b/T2b. T3 (`--experts torch`) and T4 (`--experts vllm`) are recorded (`pass: null`, exit 0): all their row-invariance and run-to-run checks are bitwise too; in both, native train vs rollout first differs at `gate` for 986 rows and at `route` for 38, with 0 rows equal.
