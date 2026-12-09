# RFC #872 task 22 on H100: eager-step profile, results (handoff `1c3e845ed`)

## Allocation

- Job `<JOB_7>`, 2 nodes x 4 H100, NumCPUs 176 (88 per node). This task used one whole node, node-b (the job's second node), exclusive; node-a ran another task (#872 T25 P4m, 1 GPU) at the same time.
- `rr_ep` step on node-b: start 2026-12-09T23:29:32Z, end 2026-12-09T23:41:39Z (UTC); `rr_ep` exit 1.
- Tier X not run (main part only: build, N1 S1 S2 N2, table).

## build/build-check-ep.txt

```
tree: 1c3e845ed (code = 60ff15493)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 vllm 0.19.1
ninja: yes
build seconds: 134
ep 1c3e845ed review_fix True task22_c_ext True det_gemm_sm90 True
BUILD OK
```

## Arms (`rr-ep.log`)

```
2026-12-09T23:29:32Z rr_ep start job nodes=2 cpus_per_node=88 tier_x=no (inner run on the job's second node by the site, see SUMMARY)
2026-12-09T23:31:57Z arm N1 (native) start
2026-12-09T23:35:07Z arm N1 exit=0 seconds=190
2026-12-09T23:35:07Z arm S1 (strict) start
2026-12-09T23:36:53Z arm S1 exit=1 seconds=106
2026-12-09T23:36:53Z arm S2 (strict) start
2026-12-09T23:38:41Z arm S2 exit=1 seconds=108
2026-12-09T23:38:41Z arm N2 (native) start
2026-12-09T23:41:39Z arm N2 exit=0 seconds=178
2026-12-09T23:41:39Z rr_ep exit=1 (log: rr-ep-inner.log)
```

| arm | mode | exit | seconds |
|---|---|---|---|
| N1 | native | 0 | 190 |
| S1 | strict | 1 | 106 |
| S2 | strict | 1 | 108 |
| N2 | native | 0 | 178 |

## Strict arms S1 and S2: failed at engine initialization

Both strict arms failed the same way while the vLLM engine was initializing, in the workers, before any request was generated; neither produced step rows or profiles. The routing lines in both are as expected (`requested=cublaslt_nosplitk actual=rlkernel.det_gemm.cublaslt_nosplitk.v1 fallback=false`; attention `rlkernel.attention.deterministic.v1`). Call path: Qwen3 attention `o_proj` -> `strict_row_parallel_forward` (`rl_engine/integrations/engines/rollout/vllm/runtime.py:1428`) -> `deterministic_all_reduce_inplace` (`rl_engine/distributed/algorithms/collectives.py:102`) -> `_deterministic_all_reduce_impl` (`collectives.py:77`) -> `_C.deterministic_collective_all_reduce_fused`.

Error as written in `arms/S1/run.log` (worker TP0, log prefix removed; S2 is the same):

```
    return forward_call(*args, **kwargs)
  File "<VENV>/site-packages/vllm/model_executor/models/qwen3.py", line 161, in forward
    output, _ = self.o_proj(attn_output)
  File "<VENV>/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "<VENV>/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
    return forward_call(*args, **kwargs)
  File "<RLK>/rl_engine/integrations/engines/rollout/vllm/runtime.py", line 1428, in strict_row_parallel_forward
    deterministic_all_reduce_inplace(
  File "<RLK>/rl_engine/distributed/algorithms/collectives.py", line 102, in deterministic_all_reduce_inplace
    _deterministic_all_reduce_impl(input, collective_handle)
  File "<RLK>/rl_engine/distributed/algorithms/collectives.py", line 77, in _deterministic_all_reduce_impl
    _C.deterministic_collective_all_reduce_fused(collective_handle, input, input)
RuntimeError: input requires 134217728 bytes but staging capacity is 67108864
```

Engine:

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

Unverified guess (not checked, nothing changed): 134217728 bytes = 128 MiB = 16,384 tokens x 4,096 hidden x 2 bytes (bf16), so the engine's start-up profile run with the largest batched-token count may exceed the deterministic collective's default staging capacity of 64 MiB. The offline engine in `rr_ep_run.py` does not set `max_num_batched_tokens`.

Not rerun, no setting changed. The native arms N1 and N2 ran to the end; the strict vs native table is empty because no strict arm has rows.

## `python3 rr_ep_table.py "$RR_OUT/arms"` (unchanged)

| arm | phase | wall s | steps | mixed steps | mixed: tokens | mixed: exec ms | mixed: sample ms | mixed: GPU ms | mixed: period ms | mixed: sum s | decode steps | decode: tokens | decode: exec ms | decode: sample ms | decode: GPU ms | decode: period ms | decode: sum s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N1 | sync-0 | 8.06 | 1027 | 4 | 1624.5 | 31.2 | 1.301 | 34.192 | 34.025 | 0.255 | 1023 | 121 | 1.742 | 0.932 | 7.536 | 7.546 | 7.689 |
| N1 | async-0 | 18.94 | 2289 | 236 | 290.5 | 23.723 | 1.26 | 20.788 | 25.256 | 6.19 | 2053 | 127 | 1.736 | 0.912 | 7.08 | 6.782 | 12.739 |
| N1 | sync-1 | 7.94 | 1027 | 4 | 1624.5 | 27.151 | 1.224 | 28.995 | 28.795 | 0.218 | 1023 | 121 | 1.731 | 0.931 | 7.516 | 7.525 | 7.701 |
| N1 | async-1 | 18.90 | 2289 | 238 | 287.5 | 22.806 | 1.222 | 20.638 | 24.339 | 5.963 | 2051 | 127 | 1.689 | 0.899 | 7.07 | 6.796 | 12.922 |
| N2 | sync-0 | 8.09 | 1027 | 3 | 3274 | 32.861 | 1.216 | 39.68 | 34.764 | 0.223 | 1024 | 121.0 | 1.654 | 0.924 | 7.609 | 7.618 | 7.827 |
| N2 | async-0 | 19.02 | 2289 | 235 | 292 | 23.153 | 1.203 | 20.43 | 24.66 | 6.083 | 2054 | 127.0 | 1.642 | 0.901 | 7.169 | 6.873 | 12.931 |
| N2 | sync-1 | 8.04 | 1027 | 4 | 1536.5 | 29.267 | 1.336 | 32.359 | 31.886 | 0.258 | 1023 | 121 | 1.674 | 0.92 | 7.607 | 7.639 | 7.764 |
| N2 | async-1 | 18.95 | 2289 | 237 | 291 | 22.761 | 1.199 | 20.253 | 24.291 | 5.928 | 2052 | 127.0 | 1.668 | 0.911 | 7.161 | 6.874 | 13.008 |

strict vs native (medians over each arm's repeats; x / y = native / strict):

| workload | wall s native | wall s strict | ratio | mixed period ms | decode period ms | mixed exec ms | decode exec ms | mixed GPU ms | decode GPU ms | mixed steps | decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

Profiles (rank 0; 24 steps from the first mixed step at or after the window start):
- N1 torch: N1/steps/prof-torch (first step 154)
- N1 cprofile: N1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 73.3 ms/47, aten::mm 17.8 ms/600, cudaGraphLaunch 16.0 ms/20, cudaLaunchKernel 14.6 ms/2257, vllm::unified_attention_with_output 8.4 ms/144, cudaMemcpyAsync 7.2 ms/677, cudaDeviceSynchronize 7.0 ms/2, vllm::all_reduce 6.6 ms/292
- N2 torch: N2/steps/prof-torch (first step 154)
- N2 cprofile: N2/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 75.9 ms/47, aten::mm 17.6 ms/600, cudaLaunchKernel 15.9 ms/2257, cudaGraphLaunch 15.7 ms/20, vllm::unified_attention_with_output 8.1 ms/144, cudaMemcpyAsync 7.3 ms/677, vllm::all_reduce 6.7 ms/292, cudaDeviceSynchronize 5.9 ms/2

## Deviations

- `rr_ep.sh <JOB>` always runs on the job's first node, which was busy. The run used the script's documented `--inner` mode in our own step on node-b: one task, all 88 CPUs of the node, step name `rr_ep`, `bash rr_ep.sh --inner ""` (no tier X), with `AREAL_BUNDLE`, `RR_BUNDLE_SCRIPTS` and `RR_OUT` exported as the README says. The start and exit lines of `rr-ep.log` were written by the site in the script's format.
- Tier X not run (main part only, by the site's decision).
- Failed arms S1 and S2 are under `arms/` with all their files, not under `not-green/` (site decision).
- `cprofile.prof` left out (README). Chrome traces gunzipped, redacted, gzipped again (`gzip -n`).
