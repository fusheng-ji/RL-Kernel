# RFC #872 task 22 on H100: LT_CACHE, the cached cuBLASLt op in the strict vLLM rollout (handoff `56b289a32`, code `9dc039b46`)

## Allocation

- One node of a 2 x 4 H100 job (`RR_EP_NODE`), called node-a here as the README asks; NumCPUs 184 (92 per node). The node was used by this task only while it ran.
- `rr_lt` step: start 2026-12-10T19:44:17Z, end 2026-12-10T20:09:04Z (UTC); `rr_lt exit=0`.

## build/build-check-lt.txt

```
tree: 56b289a32 (code = 9dc039b46)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 vllm 0.19.1
ninja: yes
build seconds: 141
lt 56b289a32 review_fix True task22_c_ext True det_gemm_sm90 True lt_cache_op True
BUILD OK
```

## table.md

| arm | phase | wall s | steps | mixed steps | mixed: tokens | mixed: exec ms | mixed: sample ms | mixed: GPU ms | mixed: period ms | mixed: sum s | decode steps | decode: tokens | decode: exec ms | decode: sample ms | decode: GPU ms | decode: period ms | decode: sum s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | sync-0 | 10.03 | 1028 | 5 | 3114 | 56.106 | 2.89 | 61.533 | 60.893 | 0.414 | 1023 | 121 | 1.849 | 1.919 | 9.337 | 9.342 | 9.575 |
| L1 | async-0 | 30.23 | 2289 | 235 | 291 | 48.342 | 2.764 | 45.278 | 51.471 | 12.314 | 2054 | 127.0 | 1.847 | 1.911 | 9.076 | 8.868 | 17.897 |
| L1 | sync-1 | 9.87 | 1028 | 5 | 3114 | 53.226 | 2.589 | 53.317 | 58.445 | 0.361 | 1023 | 121 | 1.734 | 1.751 | 9.322 | 9.338 | 9.493 |
| L1 | async-1 | 29.60 | 2289 | 236 | 291.0 | 47.145 | 2.468 | 43.529 | 49.913 | 11.886 | 2053 | 127 | 1.696 | 1.687 | 9.061 | 8.874 | 17.696 |
| N1 | sync-0 | 8.09 | 1028 | 4 | 5759.5 | 63.174 | 2.126 | 68.332 | 66.03 | 0.27 | 1024 | 121.0 | 1.89 | 1.022 | 7.631 | 7.651 | 7.808 |
| N1 | async-0 | 19.64 | 2289 | 234 | 291.5 | 25.903 | 1.549 | 23.359 | 27.824 | 6.78 | 2055 | 127 | 1.842 | 0.982 | 7.185 | 6.873 | 12.847 |
| N1 | sync-1 | 8.03 | 1028 | 4 | 5653.0 | 29.704 | 1.364 | 60.051 | 44.387 | 0.23 | 1024 | 121.0 | 1.795 | 0.976 | 7.634 | 7.632 | 7.787 |
| N1 | async-1 | 19.26 | 2289 | 235 | 291 | 24.739 | 1.534 | 21.899 | 26.667 | 6.417 | 2054 | 127.0 | 1.827 | 0.978 | 7.184 | 6.881 | 12.828 |
| N2 | sync-0 | 8.15 | 1028 | 5 | 2619 | 31.353 | 1.521 | 36.552 | 33.489 | 0.271 | 1023 | 121 | 1.724 | 0.948 | 7.64 | 7.644 | 7.811 |
| N2 | async-0 | 19.80 | 2289 | 236 | 291.0 | 26.43 | 1.703 | 24.462 | 28.509 | 6.901 | 2053 | 127 | 1.885 | 0.975 | 7.201 | 6.884 | 12.891 |
| N2 | sync-1 | 8.06 | 1028 | 4 | 5559.0 | 31.91 | 1.224 | 60.985 | 46.751 | 0.237 | 1024 | 121.0 | 1.9 | 1.004 | 7.65 | 7.667 | 7.804 |
| N2 | async-1 | 19.42 | 2289 | 236 | 291.0 | 25.444 | 1.494 | 22.773 | 27.329 | 6.583 | 2053 | 127 | 1.811 | 0.943 | 7.176 | 6.9 | 12.826 |
| S1 | sync-0 | 9.87 | 1028 | 4 | 5653.0 | 93.755 | 2.835 | 96.869 | 96.722 | 0.385 | 1024 | 121.0 | 1.891 | 1.722 | 9.29 | 9.29 | 9.463 |
| S1 | async-0 | 33.52 | 2289 | 236 | 291.0 | 62.382 | 2.838 | 58.968 | 65.564 | 15.711 | 2053 | 127 | 1.894 | 1.724 | 9.041 | 8.811 | 17.793 |
| S1 | sync-1 | 9.84 | 1028 | 4 | 5494.5 | 83.168 | 2.738 | 92.42 | 87.081 | 0.37 | 1024 | 121.0 | 1.89 | 1.72 | 9.295 | 9.293 | 9.449 |
| S1 | async-1 | 33.46 | 2289 | 233 | 292 | 61.952 | 2.812 | 59.549 | 65.121 | 15.282 | 2056 | 127.0 | 1.895 | 1.721 | 9.023 | 8.863 | 18.162 |
| S2 | sync-0 | 9.96 | 1028 | 5 | 2265 | 78.251 | 3.721 | 81.725 | 82.202 | 0.482 | 1023 | 121 | 2.1 | 1.918 | 9.292 | 9.296 | 9.455 |
| S2 | async-0 | 33.62 | 2289 | 235 | 292 | 62.423 | 3.194 | 59.698 | 66.056 | 15.722 | 2054 | 127.0 | 2.007 | 1.863 | 9.05 | 8.834 | 17.881 |
| S2 | sync-1 | 9.90 | 1028 | 5 | 2926 | 64.588 | 2.892 | 68.821 | 68.702 | 0.436 | 1023 | 121 | 1.975 | 1.833 | 9.291 | 9.285 | 9.437 |
| S2 | async-1 | 33.07 | 2289 | 235 | 290 | 61.658 | 2.993 | 58.308 | 65.011 | 15.391 | 2054 | 127.0 | 1.907 | 1.743 | 9.018 | 8.756 | 17.659 |

strict vs native (medians over each group's repeats; x / y = N / S):

| workload | wall s N | wall s S | ratio | mixed period ms | decode period ms | mixed exec ms | decode exec ms | mixed GPU ms | decode GPU ms | mixed steps | decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 8.072 | 9.884 | 1.224 | 45.569 / 84.642 | 7.647 / 9.291 | 31.632 / 80.71 | 1.842 / 1.933 | 60.518 / 87.072 | 7.637 / 9.291 | 4.5 | 1023.5 |
| async | 19.529 | 33.49 | 1.715 | 27.577 / 65.343 | 6.883 / 8.822 | 25.673 / 62.167 | 1.835 / 1.901 | 23.066 / 59.258 | 7.184 / 9.032 | 235.0 | 2054.0 |

strict + LT_CACHE vs native (medians over each group's repeats; x / y = N / L):

| workload | wall s N | wall s L | ratio | mixed period ms | decode period ms | mixed exec ms | decode exec ms | mixed GPU ms | decode GPU ms | mixed steps | decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 8.072 | 9.952 | 1.233 | 45.569 / 59.669 | 7.647 / 9.34 | 31.632 / 54.666 | 1.842 / 1.792 | 60.518 / 57.425 | 7.637 / 9.329 | 5.0 | 1023.0 |
| async | 19.529 | 29.912 | 1.532 | 27.577 / 50.692 | 6.883 / 8.871 | 25.673 / 47.743 | 1.835 / 1.772 | 23.066 / 44.404 | 7.184 / 9.069 | 235.5 | 2053.5 |

strict + LT_CACHE vs strict (medians over each group's repeats; x / y = S / L):

| workload | wall s S | wall s L | ratio | mixed period ms | decode period ms | mixed exec ms | decode exec ms | mixed GPU ms | decode GPU ms | mixed steps | decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 9.884 | 9.952 | 1.007 | 84.642 / 59.669 | 9.291 / 9.34 | 80.71 / 54.666 | 1.933 / 1.792 | 87.072 / 57.425 | 9.291 / 9.329 | 5.0 | 1023.0 |
| async | 33.49 | 29.912 | 0.893 | 65.343 / 50.692 | 8.822 / 8.871 | 62.167 / 47.743 | 1.901 / 1.772 | 59.258 / 44.404 | 9.032 / 9.069 | 235.5 | 2053.5 |

Bits (phase `bits`, 192 requests, per-request seeds; each arm against the first arm
of its reference group: strict-family arms S*, L* against S1, native against N1):

| arm | tokens | digest | reference | differing requests | token / logprob mismatches | first |
|---|---:|---|---|---:|---|---|
| L1 | 28770 | 483b8784d5709988 | S1 | 0 | 0 / 0 | - |
| N1 | 28770 | 138e48162ee51df8 | N1 | - | - | - |
| N2 | 28770 | 9c686d8a55b22c07 | N1 | 134 | 86 / 9698 | [0, 0] |
| S1 | 28770 | 483b8784d5709988 | S1 | - | - | - |
| S2 | 28770 | 483b8784d5709988 | S1 | 0 | 0 / 0 | - |

Cached cuBLASLt op probes (per rank: enabled, plans / heuristic calls / hits,
handles / workspaces), after init (includes CUDA-graph capture), warm-up, timed, end:

| arm | tag | enabled | plans | heuristic | hits | handles | workspaces |
|---|---|---|---|---|---|---|---|
| L1 | init | True/True/True/True | 517/517/517/517 | 517/517/517/517 | 37213/37213/37213/37213 | 1/1/1/1 | 3/3/3/3 |
| L1 | warm | True/True/True/True | 559/559/559/559 | 559/559/559/559 | 38023/38023/38023/38023 | 1/1/1/1 | 3/3/3/3 |
| L1 | timed | True/True/True/True | 1190/1190/1190/1190 | 1190/1190/1190/1190 | 113290/113290/113290/113290 | 1/1/1/1 | 3/3/3/3 |
| L1 | end | True/True/True/True | 1319/1319/1319/1319 | 1319/1319/1319/1319 | 193282/193282/193282/193282 | 1/1/1/1 | 3/3/3/3 |
| N1 | init | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N1 | warm | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N1 | timed | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N1 | end | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N2 | init | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N2 | warm | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N2 | timed | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| N2 | end | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S1 | init | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S1 | warm | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S1 | timed | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S1 | end | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S2 | init | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S2 | warm | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S2 | timed | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| S2 | end | False/False/False/False | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |

Profiles (rank 0; 24 steps from the first mixed step at or after the window start):
- L1 torch: L1/steps/prof-torch (first step 154)
- L1 cprofile: L1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 71.4 ms/47, vllm::unified_attention_with_output 41.7 ms/144, cudaGraphLaunch 37.4 ms/20, cudaLaunchKernel 37.4 ms/5869, aten::empty 14.0 ms/3686, aten::copy_ 11.3 ms/1901, cudaMemcpyAsync 10.9 ms/845, cudaDeviceSynchronize 7.4 ms/2
- N1 torch: N1/steps/prof-torch (first step 154)
- N1 cprofile: N1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 59.7 ms/47, cudaGraphLaunch 22.5 ms/20, aten::mm 18.8 ms/600, cudaLaunchKernel 17.8 ms/2257, cudaMemcpyAsync 8.2 ms/677, vllm::unified_attention_with_output 8.2 ms/144, vllm::all_reduce 6.5 ms/292, cudaDeviceSynchronize 5.8 ms/2
- N2 torch: N2/steps/prof-torch (first step 154)
- N2 cprofile: N2/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 73.8 ms/47, aten::mm 18.1 ms/600, cudaLaunchKernel 16.2 ms/2257, cudaGraphLaunch 15.8 ms/20, vllm::unified_attention_with_output 8.3 ms/144, cudaMemcpyAsync 7.4 ms/677, vllm::all_reduce 6.8 ms/292, cudaDeviceSynchronize 6.8 ms/2
- S1 torch: S1/steps/prof-torch (first step 154)
- S1 cprofile: S1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 73.9 ms/45, aten::mm 69.0 ms/600, vllm::unified_attention_with_output 44.3 ms/144, cudaGraphLaunch 37.8 ms/20, cudaLaunchKernel 33.6 ms/5869, aten::empty 11.7 ms/3086, aten::copy_ 11.6 ms/1901, cudaMemcpyAsync 9.8 ms/845
- S2 torch: S2/steps/prof-torch (first step 154)
- S2 cprofile: S2/steps/prof-cprofile (first step 154)
  top self CPU over the window: aten::mm 83.1 ms/600, cudaGraphLaunch 64.8 ms/20, cudaEventSynchronize 48.7 ms/46, vllm::unified_attention_with_output 43.5 ms/144, cudaLaunchKernel 37.0 ms/5869, aten::empty 11.7 ms/3086, aten::copy_ 11.6 ms/1901, cudaMemcpyAsync 11.0 ms/845

## gate.md

lane: PASS   L1: PASS

| scope | gate | pass | detail |
|---|---|---|---|
| lane | build | yes | build-check-lt.txt ends with BUILD OK |
| L1 | pytest #1070 (cached op, contract env) | yes | exit=0; 38 passed, 1 warning in 7.46s |
| lane | pytest T22 fast path + SM90 linear | yes | exit=0; 42 passed, 18 warnings in 8.37s |
| lane | N1 exit 0 | yes | exit=0 seconds=192 |
| lane | N1 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | N1 forced lengths | yes | all phases |
| lane | S1 exit 0 | yes | exit=0 seconds=321 |
| lane | S1 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | S1 forced lengths | yes | all phases |
| lane | S1 strict routes | yes | gemm route lines 1, lt_cache=on False (want False) |
| lane | S1 readback | yes | 10 files |
| lane | S1 cached op enabled in every worker = False | yes | per rank [False, False, False, False] |
| L1 | L1 exit 0 | yes | exit=0 seconds=301 |
| L1 | L1 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| L1 | L1 forced lengths | yes | all phases |
| L1 | L1 strict routes | yes | gemm route lines 1, lt_cache=on True (want True) |
| L1 | L1 readback | yes | 10 files |
| L1 | L1 cached op enabled in every worker = True | yes | per rank [True, True, True, True] |
| lane | S2 exit 0 | yes | exit=0 seconds=313 |
| lane | S2 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | S2 forced lengths | yes | all phases |
| lane | S2 strict routes | yes | gemm route lines 1, lt_cache=on False (want False) |
| lane | S2 readback | yes | 10 files |
| lane | S2 cached op enabled in every worker = False | yes | per rank [False, False, False, False] |
| lane | N2 exit 0 | yes | exit=0 seconds=185 |
| lane | N2 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | N2 forced lengths | yes | all phases |
| L1 | L1 capture used the cached op | yes | after init: plans [517, 517, 517, 517], workspaces [3, 3, 3, 3] (want >= 128 plans and >= 2 workspaces per rank) |
| L1 | L1 eager steps used the cached op | yes | cache hits during the timed phases per rank: [75267, 75267, 75267, 75267] |
| lane | S2 bits = S1 | yes | 0 of 192 requests differ, 28770 tokens |
| L1 | L1 bits = S1 | yes | 0 of 192 requests differ, 28770 tokens |
| info | N2 bits = N1 (native, not gated) | NO | 134 of 192 requests differ |

## Deviations

- None in the run: `RR_EP_NODE=<node> bash rr_lt.sh <JOB>` from the login shell with a new `RR_OUT` and the tree cloned at this branch's tip, capped at 45 min (the README asks for 45 min).
- The node the run used is the job's second node; it is called node-a here, as the README asks.
- `cprofile.prof` is left out (binary with file paths); the `cprofile-*.txt` tables and the Chrome traces are redacted (traces gunzipped, redacted, gzipped again with `gzip -n`).
