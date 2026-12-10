# RFC #872 task 22 on H100: eager-step profile, attempt 3 results with tier X (handoff `4409c4604`, code `60ff15493`)

## Allocation

- Job `<JOB_10>`, 2 nodes x 4 H100, NumCPUs 184 (92 per node). This task used one whole node, node-a (`RR_EP_NODE`), exclusive.
- `rr_ep` step on node-a: start 2026-12-10T17:39:52Z, end 2026-12-10T18:02:07Z (UTC); `rr_ep exit=0`.
- Tier X run (`rr_ep.sh <JOB> X`: build, N1 S1 S2 N2, X1, table). X1 is recorded only.

## build/build-check-ep.txt

```
tree: 4409c4604 (code = 60ff15493)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 vllm 0.19.1
ninja: yes
build seconds: 142
ep 4409c4604 review_fix True task22_c_ext True det_gemm_sm90 True
BUILD OK
```

## Arms (`rr-ep.log`)

```
2026-12-10T17:39:52Z rr_ep start job nodes=2 run_node=node-a cpus_per_node=92 tier_x=X
2026-12-10T17:42:25Z arm N1 (native) start
2026-12-10T17:45:29Z arm N1 exit=0 seconds=184
2026-12-10T17:45:29Z arm S1 (strict) start
2026-12-10T17:50:41Z arm S1 exit=0 seconds=312
2026-12-10T17:50:41Z arm S2 (strict) start
2026-12-10T17:55:52Z arm S2 exit=0 seconds=311
2026-12-10T17:55:52Z arm N2 (native) start
2026-12-10T17:58:54Z arm N2 exit=0 seconds=182
2026-12-10T17:58:54Z arm X1 (strict, RL_KERNEL_DET_GEMM_BACKEND=sm90) start
2026-12-10T18:02:06Z arm X1 exit=1 seconds=192
2026-12-10T18:02:06Z tier X failed (recorded only)
2026-12-10T18:02:07Z rr_ep exit=0 (log: rr-ep-inner.log)
```

## Owner-session checks (data)

| arm | status.txt | scheduler line (8192 / 128 / async) | `[RL-Kernel][route]` lines in run.log | routes.txt det_gemm line | readback files |
|---|---|---|---:|---|---:|
| N1 | `exit=0 seconds=184` | yes | 0 | - | 0 |
| S1 | `exit=0 seconds=312` | yes | 18 | yes | 10 |
| S2 | `exit=0 seconds=311` | yes | 18 | yes | 10 |
| N2 | `exit=0 seconds=182` | yes | 0 | - | 0 |
| X1 | `exit=1 seconds=192` | no | 14 | - | 10 |

X1 `routes.txt` (data):

```
      4 [RL-Kernel][route] framework=vllm target=rollout module=attention requested=rl_kernel actual=rlkernel.attention.deterministic.v1 fallback=false
      4 [RL-Kernel][route] framework=vllm target=rollout module=ffn requested=rl_kernel actual=rlkernel.cuda.det_gemm_swiglu fallback=false
      6 [RL-Kernel][route] mode=strict module=gemm requested=sm90 actual=rlkernel.det_gemm.sm90.v1 fallback=false
```

## `python3 rr_ep_table.py "$RR_OUT/arms"`

| arm | phase | wall s | steps | mixed steps | mixed: tokens | mixed: exec ms | mixed: sample ms | mixed: GPU ms | mixed: period ms | mixed: sum s | decode steps | decode: tokens | decode: exec ms | decode: sample ms | decode: GPU ms | decode: period ms | decode: sum s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N1 | sync-0 | 8.10 | 1028 | 4 | 5759.5 | 59.672 | 1.443 | 65.199 | 61.804 | 0.255 | 1024 | 121.0 | 1.826 | 1.001 | 7.637 | 7.652 | 7.827 |
| N1 | async-0 | 19.42 | 2289 | 235 | 291 | 24.346 | 1.449 | 21.581 | 26.157 | 6.385 | 2054 | 127.0 | 1.803 | 0.983 | 7.225 | 6.925 | 13.02 |
| N1 | sync-1 | 8.10 | 1028 | 5 | 2435 | 28.763 | 1.179 | 35.54 | 30.308 | 0.261 | 1023 | 121 | 1.805 | 0.992 | 7.645 | 7.655 | 7.796 |
| N1 | async-1 | 19.29 | 2289 | 236 | 291.0 | 24.38 | 1.48 | 21.575 | 26.159 | 6.435 | 2053 | 127 | 1.795 | 0.957 | 7.187 | 6.887 | 12.836 |
| N2 | sync-0 | 8.27 | 1028 | 5 | 2926 | 34.377 | 1.321 | 39.326 | 35.752 | 0.285 | 1023 | 121 | 1.731 | 0.949 | 7.649 | 7.643 | 7.892 |
| N2 | async-0 | 19.92 | 2289 | 235 | 291 | 26.264 | 1.611 | 23.95 | 28.29 | 6.883 | 2054 | 127.0 | 1.844 | 1.0 | 7.208 | 6.91 | 13.024 |
| N2 | sync-1 | 8.06 | 1028 | 4 | 5653.0 | 31.499 | 1.4 | 60.398 | 45.906 | 0.233 | 1024 | 121.0 | 1.813 | 0.982 | 7.643 | 7.656 | 7.814 |
| N2 | async-1 | 19.27 | 2289 | 235 | 290 | 24.345 | 1.423 | 21.517 | 26.087 | 6.301 | 2054 | 127.0 | 1.793 | 0.965 | 7.196 | 6.904 | 12.96 |
| S1 | sync-0 | 9.95 | 1028 | 5 | 3114 | 74.699 | 2.586 | 87.024 | 77.18 | 0.472 | 1023 | 121 | 1.829 | 1.713 | 9.3 | 9.322 | 9.455 |
| S1 | async-0 | 33.59 | 2289 | 235 | 290 | 61.012 | 2.643 | 59.22 | 63.992 | 15.237 | 2054 | 127.0 | 1.821 | 1.69 | 9.038 | 8.911 | 18.342 |
| S1 | sync-1 | 9.82 | 1028 | 4 | 5559.0 | 77.602 | 2.639 | 94.612 | 80.454 | 0.335 | 1024 | 121.0 | 1.834 | 1.713 | 9.295 | 9.304 | 9.464 |
| S1 | async-1 | 33.04 | 2289 | 236 | 290.0 | 60.825 | 2.667 | 57.358 | 63.805 | 15.154 | 2053 | 127 | 1.837 | 1.711 | 9.025 | 8.857 | 17.874 |
| S2 | sync-0 | 10.03 | 1028 | 4 | 5559.0 | 95.327 | 3.726 | 99.332 | 99.723 | 0.402 | 1024 | 121.0 | 2.006 | 1.891 | 9.349 | 9.336 | 9.606 |
| S2 | async-0 | 33.57 | 2289 | 236 | 287.0 | 62.022 | 3.005 | 59.094 | 65.413 | 15.681 | 2053 | 127 | 1.963 | 1.838 | 9.079 | 8.884 | 17.875 |
| S2 | sync-1 | 9.91 | 1028 | 5 | 2926 | 64.66 | 2.809 | 67.389 | 68.404 | 0.397 | 1023 | 121 | 1.971 | 1.86 | 9.34 | 9.351 | 9.497 |
| S2 | async-1 | 33.40 | 2289 | 236 | 286.5 | 61.655 | 3.064 | 58.883 | 65.085 | 15.536 | 2053 | 127 | 1.961 | 1.847 | 9.088 | 8.875 | 17.849 |

strict vs native (medians over each arm's repeats; x / y = native / strict):

| workload | wall s native | wall s strict | ratio | mixed period ms | decode period ms | mixed exec ms | decode exec ms | mixed GPU ms | decode GPU ms | mixed steps | decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 8.1 | 9.932 | 1.226 | 40.829 / 78.817 | 7.654 / 9.329 | 32.938 / 76.15 | 1.809 / 1.903 | 49.862 / 90.818 | 7.644 / 9.32 | 4.5 | 1023.5 |
| async | 19.351 | 33.487 | 1.731 | 26.158 / 64.538 | 6.907 / 8.88 | 24.363 / 61.334 | 1.799 / 1.899 | 21.578 / 58.989 | 7.202 / 9.059 | 236.0 | 2053.0 |

Profiles (rank 0; 24 steps from the first mixed step at or after the window start):
- N1 torch: N1/steps/prof-torch (first step 154)
- N1 cprofile: N1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 65.9 ms/47, cudaGraphLaunch 24.6 ms/20, aten::mm 17.8 ms/600, cudaLaunchKernel 15.9 ms/2257, vllm::unified_attention_with_output 8.3 ms/144, cudaMemcpyAsync 7.5 ms/677, vllm::all_reduce 6.8 ms/292, cudaDeviceSynchronize 5.7 ms/2
- N2 torch: N2/steps/prof-torch (first step 154)
- N2 cprofile: N2/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 64.2 ms/47, aten::mm 19.8 ms/600, cudaLaunchKernel 18.2 ms/2257, cudaGraphLaunch 16.8 ms/20, vllm::unified_attention_with_output 9.1 ms/144, cudaMemcpyAsync 8.9 ms/677, vllm::all_reduce 7.3 ms/292, cuLaunchKernelEx 6.0 ms/648
- S1 torch: S1/steps/prof-torch (first step 154)
- S1 cprofile: S1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 73.6 ms/47, aten::mm 65.7 ms/600, vllm::unified_attention_with_output 44.1 ms/144, cudaGraphLaunch 37.7 ms/20, cudaLaunchKernel 37.0 ms/5869, aten::copy_ 11.5 ms/1901, aten::empty 11.4 ms/3086, cudaMemcpyAsync 10.9 ms/845
- S2 torch: S2/steps/prof-torch (first step 154)
- S2 cprofile: S2/steps/prof-cprofile (first step 154)
  top self CPU over the window: aten::mm 79.7 ms/600, cudaGraphLaunch 58.8 ms/20, vllm::unified_attention_with_output 43.5 ms/144, cudaEventSynchronize 42.6 ms/47, cudaLaunchKernel 37.8 ms/5869, aten::empty 11.7 ms/3086, aten::copy_ 11.5 ms/1901, cudaMemcpyAsync 11.2 ms/845

## Deviations

- Attempt 3 of this round, new `RR_OUT`, folder `-results-a3/` (the coordinator asked for a3; the README names a2, which holds attempt 2). Attempts 1 and 2 are unchanged in `../rfc872-t22-eager-profile-20261210-results/` and `../rfc872-t22-eager-profile-20261210-results-a2/`.
- `rr_ep.sh` was started from the login shell with `RR_EP_NODE` set to the job's first node (node-a), as the README describes, capped at 45 min (the README estimates 45 min with X).
- `cprofile.prof` (binary with file paths) is left out, as the README says; the `cprofile-*.txt` tables and the gzipped Chrome traces are redacted (traces gunzipped, redacted, gzipped again).
