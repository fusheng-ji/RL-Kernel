# RFC #872 task 22 (#907), H100: the strict rollout with #1070's cached cuBLASLt op

This run measures the strict vLLM rollout with #1070's cached cuBLASLt GEMM turned on (`RL_KERNEL_DET_GEMM_LT_CACHE=1`).

Before the run:
- On H100 the strict GEMM (`cublaslt_nosplitk`) costs about 120 µs of host time per `torch.mm` call. On torch < 2.13 that call re-parses `CUBLAS_WORKSPACE_CONFIG` on every handle lookup.
- #1070 adds a cuBLASLt op with its own handle, its own workspace and a cached plan. It is opt-in and takes about 13 µs per call.
- What was not known: whether the op survives vLLM's CUDA-graph capture inside the strict rollout, and whether it keeps the rollout's bits.

Setup:
- Tree: areal-dev + round 1 + #907 (`60ff15493`, the round 3 tree) merged with #1070 (`17dcb07f1`). The merge is `9dc039b46`. Its one conflict is in `det_gemm._report_strict_route_once`: both sides add the same early return, and #1070's version was kept.
- Hardware: 1 × 4 H100, one node used by nothing else. Model: Qwen3-8B, vLLM TP4 offline engine (`FULL_DECODE_ONLY` CUDA graphs, async scheduling, `max_num_batched_tokens` 8192).
- Software: torch 2.10.0+cu129, vLLM 0.19.1.
- Workloads (the same as the eager profile):
  - sync: 128 requests at once, so almost every step is a graph decode step;
  - async: requests admitted continuously, so many steps are eager mixed prefill/decode steps.
  - Two repeats each.
- Arms, run in the order N1 S1 L1 S2 N2:
  - **N** native;
  - **S** strict (cuBLASLt contract, `cublaslt_nosplitk` GEMM);
  - **L** strict + `RL_KERNEL_DET_GEMM_LT_CACHE=1`.

Packages:
- handoff: fork branch `handoff/h100-rfc872-t22-lt-cache-20261211` @ `56b289a32`
- results: `handoff/h100-rfc872-t22-lt-cache-results-20261211` @ `5ee1e1aca` (`SUMMARY.md`, `gate.md`, `table.md`)

## Gates (all pass)

| gate | result |
| --- | --- |
| build | `BUILD OK`. The tree code is `9dc039b46`, and the import check shows `lt_cache_op True`. |
| tests | #1070's tests (cached op = `torch.mm` bits, CUDA-graph replay, side stream) under the contract env: 38 passed. #907's fast-path, vLLM-parameter and SM90 linear tests: 42 passed. Nothing skipped. |
| routes | S: `module=gemm requested=cublaslt_nosplitk ... fallback=false`. L: the same line plus ` lt_cache=on`. The attention, FFN and logp routes are strict in both arms, and readback is written. |
| cached op in use (L) | Enabled in 4 of 4 workers. After engine start, which includes CUDA-graph capture, each rank holds 517 plans and 3 workspaces; a capture that bypassed the op would leave none. Cache hits grow by 75,267 per rank during the timed phases. In S the op is off on every rank. |
| bits | Each arm generates 192 requests with a seed per request, and every token and sampled logprob is kept exactly (`float.hex`). L1 = S1: 0 of 192 requests differ (28,770 tokens). S2 = S1: 0 of 192 (the control). Native is not run-to-run equal even with seeds (N2 vs N1: 134 of 192 differ), so it is not gated. |

## Results

![rollout wall time by step kind](lt-cache.png)

Medians in seconds over the repeats: 4 runs each for N and S, 2 for L. "Mixed" and "decode" are the summed step periods of the eager mixed steps and the graph decode steps, from the rank-0 step records.

| workload | arm | wall | vs native | mixed steps | decode steps |
| --- | --- | ---: | ---: | ---: | ---: |
| sync | native | 8.07 | | 0.25 | 7.81 |
| sync | strict | 9.88 | 1.224× | 0.41 | 9.45 |
| sync | strict + LT_CACHE | 9.95 | 1.233× | 0.39 | 9.53 |
| async | native | 19.53 | | 6.68 | 12.84 |
| async | strict | 33.49 | 1.715× | 15.55 | 17.84 |
| async | strict + LT_CACHE | 29.91 | 1.532× | 12.10 | 17.80 |

- **Async: 3.58 s of the 13.96 s gap to native (26 %).** All of it is in the eager mixed steps, which lose 3.45 s of their 8.87 s gap (39 %): the median mixed-step period falls from 65.3 to 50.7 ms and the host execute time from 62.2 to 47.7 ms (native 25.7 ms). The graph decode steps are unchanged (5.0 s gap). Captured graphs replay the same GEMM kernels, so there was no host cost there to remove.
- **Sync: no change** (L/S 1.007, within run-to-run spread). Sync is almost all graph decode.
- **Per call** (cProfile, the same 24-step window in S1 and L1, which holds 4 eager forwards): `det_gemm_linear` 145 → 58 µs, of which the cached op takes 33 µs under the profiler. The eager forward goes from 86 to 71 ms. Attention (~540 µs per call) and RMSNorm are unchanged.
- **The strict/native ratios repeat the earlier eager profile** on other nodes: 1.234× / 1.748× and 1.226× / 1.731× (sync / async).

Where the rest of the gap is:
- **eager steps** (from the eager profile, per step): attention ~+15 ms, RoPE ~+8 ms (cos/sin rebuilt per call), RMSNorm ~+5 ms;
- **graph decode:** the staging all-reduce's sync kernels and the unfused norms.

About #1070's plan cache: it adds one plan per distinct M that the eager steps see (here 517 after start-up and 1,319 per rank at the end). It is unbounded but small at this size.

`make_lt_chart.py ARMS_DIR OUT_PNG HANDOFF_DIR` redraws the chart from the results branch's `arms/` directory with the handoff's `rr_ep_table.py`.
