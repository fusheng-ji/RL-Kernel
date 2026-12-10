# RFC #872 task 22 on H100: eager-step profile, attempt 2 results (handoff `44eaef61b`)

## Allocation

- Job `<JOB_10>`, 2 nodes x 4 H100, NumCPUs 184 (92 per node). This task used one whole node, node-b (the job's second node; `RR_EP_NODE`), exclusive. node-a ran no GPU task while it ran.
- `rr_ep` step on node-b: start 2026-12-10T09:11:36Z, end 2026-12-10T09:30:16Z (UTC); `rr_ep` exit 0.
- Tier X not run (main part only: build, N1 S1 S2 N2, table), as in attempt 1.

## build/build-check-ep.txt

```
tree: 44eaef61b (code = 60ff15493)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 vllm 0.19.1
ninja: yes
build seconds: 126
ep 44eaef61b review_fix True task22_c_ext True det_gemm_sm90 True
BUILD OK
```

## Arms (`rr-ep.log`)

```
2026-12-10T09:11:36Z rr_ep start job nodes=2 run_node=node-b cpus_per_node=92 tier_x=no
2026-12-10T09:13:53Z arm N1 (native) start
2026-12-10T09:16:55Z arm N1 exit=0 seconds=182
2026-12-10T09:16:55Z arm S1 (strict) start
2026-12-10T09:22:05Z arm S1 exit=0 seconds=310
2026-12-10T09:22:05Z arm S2 (strict) start
2026-12-10T09:27:14Z arm S2 exit=0 seconds=309
2026-12-10T09:27:14Z arm N2 (native) start
2026-12-10T09:30:16Z arm N2 exit=0 seconds=182
2026-12-10T09:30:16Z rr_ep exit=0 (log: rr-ep-inner.log)
```

## Owner-session checks (data)

| arm | status.txt | scheduler line (8192 / 128 / async) | `[RL-Kernel][route]` lines in run.log | routes.txt det_gemm line | readback files |
|---|---|---|---:|---|---:|
| N1 | `exit=0 seconds=182` | yes | 0 | - | 0 |
| S1 | `exit=0 seconds=310` | yes | 18 | yes | 10 |
| S2 | `exit=0 seconds=309` | yes | 18 | yes | 10 |
| N2 | `exit=0 seconds=182` | yes | 0 | - | 0 |

## `python3 rr_ep_table.py "$RR_OUT/arms"`

| arm | phase | wall s | steps | mixed steps | mixed: tokens | mixed: exec ms | mixed: sample ms | mixed: GPU ms | mixed: period ms | mixed: sum s | decode steps | decode: tokens | decode: exec ms | decode: sample ms | decode: GPU ms | decode: period ms | decode: sum s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N1 | sync-0 | 8.08 | 1028 | 5 | 3114 | 30.659 | 1.238 | 38.552 | 31.915 | 0.269 | 1023 | 121 | 1.64 | 0.907 | 7.636 | 7.648 | 7.8 |
| N1 | async-0 | 19.14 | 2289 | 236 | 287.0 | 23.709 | 1.227 | 20.818 | 25.242 | 6.168 | 2053 | 127 | 1.667 | 0.917 | 7.203 | 6.918 | 12.961 |
| N1 | sync-1 | 8.04 | 1028 | 4 | 5559.0 | 30.676 | 1.314 | 58.9 | 46.406 | 0.232 | 1024 | 121.0 | 1.884 | 0.998 | 7.642 | 7.649 | 7.795 |
| N1 | async-1 | 19.34 | 2289 | 235 | 292 | 24.774 | 1.59 | 22.102 | 26.752 | 6.44 | 2054 | 127.0 | 1.896 | 1.007 | 7.182 | 6.882 | 12.891 |
| N2 | sync-0 | 8.11 | 1028 | 5 | 2265 | 34.656 | 1.425 | 35.738 | 36.02 | 0.277 | 1023 | 121 | 1.645 | 0.905 | 7.641 | 7.675 | 7.817 |
| N2 | async-0 | 19.58 | 2289 | 234 | 291.5 | 24.384 | 1.219 | 22.433 | 25.915 | 6.308 | 2055 | 127 | 1.672 | 0.91 | 7.23 | 6.96 | 13.264 |
| N2 | sync-1 | 8.04 | 1028 | 4 | 5759.5 | 29.017 | 1.073 | 61.116 | 44.97 | 0.229 | 1024 | 121.0 | 1.686 | 0.926 | 7.627 | 7.633 | 7.791 |
| N2 | async-1 | 19.94 | 2297 | 241 | 290 | 26.339 | 1.747 | 24.836 | 28.571 | 6.952 | 2056 | 127.0 | 1.865 | 0.99 | 7.147 | 6.865 | 12.978 |
| S1 | sync-0 | 9.96 | 1028 | 4 | 5494.5 | 97.699 | 3.588 | 102.758 | 101.562 | 0.411 | 1024 | 121.0 | 1.98 | 1.891 | 9.286 | 9.28 | 9.518 |
| S1 | async-0 | 33.79 | 2289 | 235 | 291 | 62.573 | 3.154 | 60.145 | 66.099 | 15.752 | 2054 | 127.0 | 1.946 | 1.783 | 9.039 | 8.831 | 18.025 |
| S1 | sync-1 | 9.82 | 1028 | 4 | 5494.5 | 77.052 | 3.074 | 97.632 | 80.895 | 0.333 | 1024 | 121.0 | 1.923 | 1.757 | 9.288 | 9.292 | 9.462 |
| S1 | async-1 | 33.25 | 2289 | 236 | 287.0 | 61.802 | 3.124 | 58.638 | 65.285 | 15.507 | 2053 | 127 | 1.921 | 1.751 | 9.011 | 8.76 | 17.724 |
| S2 | sync-0 | 9.95 | 1028 | 4 | 5653.0 | 95.808 | 3.055 | 99.232 | 99.524 | 0.398 | 1024 | 121.0 | 2.082 | 1.885 | 9.327 | 9.298 | 9.531 |
| S2 | async-0 | 34.33 | 2289 | 236 | 287.0 | 63.581 | 3.267 | 62.22 | 67.272 | 16.179 | 2053 | 127 | 1.962 | 1.834 | 9.072 | 8.818 | 18.133 |
| S2 | sync-1 | 9.94 | 1028 | 5 | 2435 | 64.471 | 2.338 | 70.831 | 67.479 | 0.437 | 1023 | 121 | 1.92 | 1.813 | 9.335 | 9.336 | 9.481 |
| S2 | async-1 | 34.26 | 2289 | 241 | 284 | 63.967 | 3.28 | 61.349 | 67.714 | 16.518 | 2048 | 127.0 | 1.949 | 1.784 | 9.08 | 8.744 | 17.723 |

strict vs native (medians over each arm's repeats; x / y = native / strict):

| workload | wall s native | wall s strict | ratio | mixed period ms | decode period ms | mixed exec ms | decode exec ms | mixed GPU ms | decode GPU ms | mixed steps | decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 8.062 | 9.945 | 1.234 | 40.495 / 90.209 | 7.649 / 9.295 | 30.667 / 86.43 | 1.665 / 1.952 | 48.726 / 98.432 | 7.639 / 9.308 | 4.0 | 1024.0 |
| async | 19.464 | 34.025 | 1.748 | 26.334 / 66.686 | 6.9 / 8.789 | 24.579 / 63.077 | 1.768 / 1.948 | 22.267 / 60.747 | 7.193 / 9.055 | 236.0 | 2053.0 |

Profiles (rank 0; 24 steps from the first mixed step at or after the window start):
- N1 torch: N1/steps/prof-torch (first step 154)
- N1 cprofile: N1/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 58.6 ms/47, cudaGraphLaunch 27.8 ms/20, aten::mm 17.7 ms/600, cudaLaunchKernel 17.2 ms/2257, vllm::unified_attention_with_output 8.4 ms/144, cudaMemcpyAsync 8.1 ms/677, vllm::all_reduce 6.8 ms/292, cuLaunchKernelEx 5.7 ms/648
- N2 torch: N2/steps/prof-torch (first step 154)
- N2 cprofile: N2/steps/prof-cprofile (first step 154)
  top self CPU over the window: cudaEventSynchronize 75.9 ms/47, aten::mm 17.5 ms/600, cudaGraphLaunch 16.2 ms/20, cudaLaunchKernel 16.1 ms/2257, vllm::unified_attention_with_output 8.4 ms/144, cudaMemcpyAsync 7.4 ms/677, vllm::all_reduce 7.1 ms/292, cudaDeviceSynchronize 6.7 ms/2
- S1 torch: S1/steps/prof-torch (first step 154)
- S1 cprofile: S1/steps/prof-cprofile (first step 154)
  top self CPU over the window: aten::mm 66.3 ms/600, cudaGraphLaunch 55.8 ms/20, cudaEventSynchronize 49.2 ms/47, vllm::unified_attention_with_output 44.7 ms/144, cudaLaunchKernel 37.5 ms/5869, aten::copy_ 11.6 ms/1901, aten::empty 11.6 ms/3086, cudaMemcpyAsync 10.5 ms/845
- S2 torch: S2/steps/prof-torch (first step 154)
- S2 cprofile: S2/steps/prof-cprofile (first step 154)
  top self CPU over the window: aten::mm 81.3 ms/600, cudaGraphLaunch 53.7 ms/20, cudaEventSynchronize 49.1 ms/47, vllm::unified_attention_with_output 44.6 ms/144, cudaLaunchKernel 37.2 ms/5869, aten::copy_ 11.8 ms/1901, aten::empty 11.7 ms/3086, cudaMemcpyAsync 10.7 ms/845

## Deviations

- Attempt 2 of this round, new `RR_OUT`. Attempt 1 (2026-12-10 00:29-00:41 CET, strict arms S1 and S2 stopped at engine init with the staging-capacity error) is unchanged in `../rfc872-t22-eager-profile-20261210-results/`; `not-green/attempt1/` here holds only its one-line reason.
- `rr_ep.sh` was started from the login shell with `RR_EP_NODE` set to the job's second node (node-b), as the README describes.
- `cprofile.prof` (binary with file paths) is left out, as the README says; the `cprofile-*.txt` tables and the gzipped Chrome traces are redacted (traces gunzipped, redacted, gzipped again).
