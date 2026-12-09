# nsys: one strict rollout window, row 55 cell l4-n1-policy, code 64f10a981

Profiling only, not a performance result. This is item 40 before its logp host-sync fix (`c5f035b7a`).
The job ran on B200, 1 node, 8 GPUs (TP8 = EP8), with the arms in this order:
* native;
* strict;
* strict-logpnative: strict with `RL_KERNEL_KIMI_K31_LOGP_BACKEND=native`, a diagnostic arm.

Each arm has one 8 s nsys window, started 3 s into the rollout after the second weight sync, covering all ranks.

| Arm | cudaStreamSynchronize calls | sync time (all ranks) | H2D copies | D2H copies | decode tok/s at 16 req (median, whole run) |
|---|---|---|---|---|---|
| native | 184 | 0.00 s | 53,258 | 70,614 | 5,000 |
| strict | 17,757 | 22.87 s | 44,387 | 35,512 | 2,393 |
| strict-logpnative | 368 | 0.03 s | 48,606 | 64,252 | 4,853 |

The strict arm's extra synchronisations disappear when only `logp` goes back to native, and decode recovers to
within 3 % of native. This matches item 40's attribution: before `c5f035b7a`, the strict logp seam built per-call
host tensors with a pageable H2D copy, which stalled SGLang's overlap scheduler.

`*-cuda_api_sum.csv`, `*-cuda_gpu_kern_sum.csv` and `*-cuda_gpu_mem_time_sum.csv` are `nsys stats` exports
(nsys 2025.3.2). The raw `.nsys-rep` files are not uploaded.
