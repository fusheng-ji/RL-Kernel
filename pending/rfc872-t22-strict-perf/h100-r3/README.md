# RFC #872 task 22 (#907), H100 round 3: the review fix

Round 3 re-runs #907 on H100 after the review fix (`636163bf1`, `684e4cdbd`). It covers tier 0 (tests and a fast-path probe) and the AReaL end-to-end A/B.

The two trees:
- **fix:** areal-dev + round 1 + #907 at `684e4cdbd`. The handoff tree is `4ff2ca316`; its code is the merge `60ff15493`.
- **after:** areal-dev + round 1 + #907 at `16b6468`. This tree is `1cafdb26d`, the "strict after" arm of rounds 1 and 2.

Fused native ran in the same allocation.

Setup:
- Hardware: 2 × 4 H100, one allocation.
- Model: Qwen3-8B, with a Megatron TP4 actor and vLLM TP4 rollout.
- Steps: 10 per run, and the first step is skipped in the means.
- Software: torch 2.10.0+cu129, vLLM 0.19.1.

Packages:
- handoff: fork branch `handoff/h100-rfc872-t22-review-fix-20261208` @ `028509079`
- results: `handoff/h100-rfc872-t22-review-fix-results-20261208` @ `52900a758`

The files in `data/` are copied from the results branch: placeholders such as `<WORK>` are redacted, and hosts are named node-a and node-b.

## Gates

| gate | result |
| --- | --- |
| build | `BUILD OK`. Both trees were built with `KERNEL_ALIGN_DET_GEMM_SM90=1`, and `det_gemm_kernel.cu` compiled with `-DRL_KERNEL_ENABLE_SM90` in both build logs. The fast-path probe routed `requested=sm90 actual=rlkernel.det_gemm.sm90.v1 fallback=false`. The import check shows `review_fix True` on fix and `False` on after (`data/build-check-r3.txt`). |
| tier 0 pytest | two-shot all-reduce: 2 passed, 1 skipped (TP8 on 4 GPUs). Fast-path + vLLM-parameter tests: 35 passed. `tests/backends/cuda/test_sm90_linear_wrappers.py`: 7 passed. |
| fast-path probe (`data/gpu-checks/fastpath-sm90.json`) | All 36 of 36 rows take the fast path and match the registered op bitwise. Under the old rule (equal version deltas) 30 of 36 rows pass. The 6 staging rows have version delta `[2, 1]` (fast path, op), which passes the `028509079` rule (bits equal, and both deltas ≥ 1). The saved-tensor item of that rule was not run on H100 (see below). |
| strict runs | SF and SA3 (sync): 0 mismatching tokens, max abs diff 0. YF and YA3 (async): 0 same-version mismatches. |
| probes | Every run shows the expected tree on both nodes. On the fix runs, `review_fix` and `vllm_params_transparent` are true on both nodes. On the after runs, `review_fix` is false. |
| trust | All 6 runs are TRUSTED: rc 0, 10 stats rows, the actor on the head node, 92 CPUs per role, and on native, fused RoPE on all 4 actor ranks. |

## End to end, review fix vs 16b6468

Values are steady-state means in s/step, one run per arm. Per-step data is in `data/per-step.csv`.

| sync | fused native | 16b6468 (after) | review fix | fix / after |
| --- | ---: | ---: | ---: | ---: |
| actor train | 5.72 | 6.44 | 6.46 | 1.004× |
| recompute logp | 2.31 | 2.63 | 2.63 | 1.001× |
| rollout | 11.60 | 13.85 | 13.51 | 0.975× |
| update_weights | 1.91 | 1.93 | 1.92 | 0.996× |
| step | 22.37 | 25.68 | 25.37 | 0.988× |
| step vs fused native | | 1.148× | 1.134× | |

| async (`--max-offpolicyness 1`) | fused native | 16b6468 (after) | review fix | fix / after |
| --- | ---: | ---: | ---: | ---: |
| actor train | 5.59 | 6.45 | 6.39 | 0.992× |
| recompute logp | 2.53 | 3.00 | 2.80 | 0.934× |
| rollout | 4.61 | 7.12 | 7.25 | 1.018× |
| update_weights | 3.07 | 3.09 | 3.07 | 0.995× |
| step | 16.66 | 20.64 | 20.51 | 0.994× |
| step, steps 7-10 | 16.75 | 21.63 | 21.28 | 0.984× |
| step vs fused native | | 1.239× | 1.231× | |

The review fix does not change the end-to-end step: 0.988× sync and 0.994× async. Both are within the run-to-run spread of rounds 1 and 2, where the step after/before ratio was 0.977× and 0.960× across the two sync pairs.

There are no stalls like round 1's 30 s callback timeout. update_weights takes 1.9 s on an idle engine and 2.9-4.2 s when it must pause prefetched generation, in all three async arms. The 3.00 s async recompute timer of the after arm includes one 4.25 s step (step 8, global step 7); its other steps take 2.6-3.5 s. This is the same host batch-fetch pattern as round 2.

## Host harness on H100

The harness is `benchmarks/integrations/benchmark_vllm_strict_host_overhead.py --dispatch`, run on the after and fix trees, 3 samples each. Both attempts are reported as measured:

| attempt | 16b6468 (after), µs per layer | review fix | change |
| --- | ---: | ---: | ---: |
| 1 (`data/attempt1-0F/host/`) | 232.3 | 240.8 | +8.5 µs (+3.7%) |
| 2 (`data/gpu-checks/host/`) | 264.0 | 267.9 | +3.9 µs (+1.5%) |

The two attempts differ by about 30 µs in absolute level, so only the change within one attempt is meaningful. The fix costs 4-9 µs per layer on H100, compared with 4.4 µs on B200 (126.0 → 130.4 µs). That is about 0.15-0.3 ms per eager 36-layer forward.

Strict RMSNorm per call with a vLLM `ModelWeightParameter` (attempt 2):
- registered op: 21.9 µs (after), 21.6 µs (fix);
- wrapper: 16.1 µs on after, 13.8 µs on fix.

With a plain weight, the wrapper takes 12.0 µs on after and 13.2 µs on fix.

## Version counter of the packed FFN into staging, by torch version

The fast path bumps each mutated tensor once, with `torch.autograd.graph.increment_version`, after the body. On the cuBLASLt staging path (`qwen3_ffn_packed_inference_to_staging`), the body writes with `mm(out=)`, and that write bumps the counter itself. What the registered op counts depends on the torch version:
- **torch ≤ 2.12:** the op's ADInplaceOrView kernel bumps once and runs the body below ADInplaceOrView, so the body's own bump is not counted. The op gives +1 and the fast path +2. This is the `[2, 1]` in the 6 staging rows here, on 2.10. A CPU check of a minimal `mm(out=)` custom op gives the same on 2.7.1, 2.8, 2.11 and 2.12.
- **torch ≥ 2.13:** the op does not suppress the inner bump. Both give +2 (CPU check on 2.13 and 2.14).

The check is in `version_bump_probe.py`, with its output in `data/version-bump-cpu.txt`.

Bodies that write through raw kernels (in-place and staging all-reduce, staging reserve) give equal deltas on every version. In all cases the counter changes, and the values are bitwise equal.

Nothing reads the size of a version delta: autograd's saved-tensor check compares with `!=`, vLLM does not read `_version`, and rl_engine uses `_version` only as an equality cache key. On both paths, a tensor saved for backward and then written this way still makes backward raise: this holds in the same CPU check on every version listed above. That item of the probe was not run on H100 in this round.

## Attempt 1

Attempt 1 built without `KERNEL_ALIGN_DET_GEMM_SM90=1` and ran tier 0 without `CUBLAS_WORKSPACE_CONFIG` / `CUBLASLT_WORKSPACE_SIZE`. The probe passed 12 of 36 rows, because the SM90 and staging rows need that build and that environment, so the round stopped at tier 0. Its probe and host files are in `data/attempt1-0F/`.
