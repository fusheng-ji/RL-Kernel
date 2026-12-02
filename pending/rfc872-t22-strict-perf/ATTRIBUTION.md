# Task 22 attribution: where the strict arm's step time goes (round-1 re-run)

Source data: origin branch `handoff/h100-areal-rerun-results-20261129` (commit `117f44793`),
runs S2/S2b (native, fused RoPE, sync), S3 (RL-Kernel round 1, sync), Y2 (RL-Kernel round 1,
async), Y3 (native fused, async), profiles P2 (native fused) and P3 (RL-Kernel round 1), and the
round-1 report `reports/experiments/areal-cuda-graph/README.md` on `perf/areal-training-overhead-round1`
(vLLM single-GPU probe). Layout: 2 x 4 H100, Qwen3-8B BF16, Megatron TP4 actor, vLLM TP4 rollout,
`optimization_level=0`, `cudagraph_mode=FULL_DECODE_ONLY`, capture sizes 1..128, `max_num_seqs=128`,
9 micro-batches of up to 16,384 tokens per train call.

Written before any code change. Numbers marked "inferred" are estimates, not measurements.

## 1. Step gap to fused native

| s/step (10 steps) | native fused (S2) | RL-Kernel round 1 (S3) | gap | share of gap |
| --- | ---: | ---: | ---: | ---: |
| actor train | 5.41 | 6.85 | +1.44 | 34% |
| recompute logp | 2.26 | 2.83 | +0.57 | 14% |
| rollout | 11.55 | 13.68 | +2.13 | 51% |
| weight update | 1.91 | 1.94 | +0.03 | 1% |
| end-to-end step (sync) | 21.98 | 26.16 | +4.18 (1.19x) | |
| end-to-end step (async, Y3 vs Y2) | 16.52 | 20.90 | +4.38 (1.26x) | rollout-bound |

## 2. Target (b): deterministic TP all-reduce (training side, and vLLM prefill)

Profiles (rank 0, actor version 3; GPU time per call, profiler-inflated but the collective is
bandwidth-bound so its kernel time is close to real):

| | native fused (P2) | RL-Kernel round 1 (P3) |
| --- | ---: | ---: |
| train call: TP communication | RS 0.50 s (1314 x 381 us) + AG 0.73 s (1971 x 372 us) = 1.24 s | det all-reduce 2.16 s (1629 x 1.33 ms) |
| recompute call: TP communication | RS 0.23 s + AG 0.23 s = 0.46 s (657 + 657 calls) | det all-reduce 0.86 s (648 x 1.33 ms) |

- Native runs Megatron sequence parallel (reduce-scatter + all-gather, NCCL ring). The strict arm
  runs a full all-reduce on the fixed tree (`cuda_ipc_fixed_tree`).
- Message size: ~16k tokens x 4096 x 2 B = ~128 MB per call (9 micro-batches per call, 1.26 M
  generated tokens per 10 steps plus prompts).
- Large-message path today (`all_reduce_fused`, > 256 KB): wait kernel, D2D copy of the whole input
  into the IPC payload, publish kernel, wait kernel, one-shot reduce kernel (each rank reads all
  4 peers' full payloads: 3 x M remote bytes per rank), publish kernel. Kernel time 1.19 ms of the
  1.33 ms range; the remote read rate is ~3 x 128 MB / 1.19 ms = ~320 GB/s.
- NCCL RS + AG moves 2 x 3/4 x M = 1.5 x M remote bytes per rank; the one-shot tree moves 3 x M.
  A two-shot fixed tree (each rank reduces 1/4 of the elements with the same per-element tree,
  then all ranks gather the reduced quarters) moves 1.5 x M, the same as NCCL, and is bitwise
  identical by construction because every element is still evaluated by the same tree.
- Excess over native TP communication: train +0.93 s, recompute +0.40 s per call, i.e. about
  65-70% of the train (+1.44 s) and recompute (+0.57 s) gaps. Halving the remote traffic should
  bring the all-reduce to ~0.7 ms per call (inferred): about -1.0 s train and -0.4 s recompute per
  step, i.e. sync step 26.2 -> ~24.8 s (1.19x -> ~1.13x, inferred).
- In async mode training overlaps rollout, so (b) does not shorten the async step except through
  vLLM's own all-reduce (prefill and decode batches > 32 tokens use the same > 256 KB path).

## 3. Target (a): rollout host overhead from per-forward wrappers

- vLLM single-GPU probe (round-1 report, TP1, batch 128): eager decode 69.5 ms/step for RL-Kernel
  round 1 vs 23.8 ms native (+45.7 ms per eager forward, ~1.27 ms per layer); graph decode 14.6 vs
  13.1 ms; prefill 0.538 vs 0.402 s. The eager/graph gap is host overhead: cuBLASLt heuristic queries
  (~77 us vs ~47 us per GEMM), FA4 CuTe Python dispatch, RL-Kernel wrappers and `torch.library`
  custom-op dispatch.
- With `FULL_DECODE_ONLY`, every step that contains a prefill (a newly admitted request) runs the
  model eagerly through all wrapper layers. Pure decode steps replay the graph, where wrapper cost
  is zero, but the LM head, sampler and strict logp path still run eagerly every step.
- **Sync** (S3): all 128 requests are admitted at once (vLLM log: `Waiting: 0` from the first
  interval), so only a handful of steps are eager. The +2.13 s rollout gap is spread over ~1000
  decode steps (~2 ms per step): graph-replayed strict kernels plus the per-step eager LM-head /
  sampler / logp path (inferred; no rollout-side profile exists).
- **Async** (Y2, `max_concurrent_rollouts=256`, `max_num_seqs=128`): the vLLM log shows `Running: 128,
  Waiting: 31..101` repeatedly, i.e. requests are admitted continuously as others finish. Each
  admission makes that step a mixed prefill+decode batch, which runs eagerly. With ~60-128 such
  steps per training step at ~+46 ms each, the wrappers cost ~2.8-5.9 s per step (inferred), which
  covers the whole +4.38 s async gap. This is why round 1 (training side only) gave no async gain.

## 4. Conclusion and order

| item | sync step | async step | measurable on B200 |
| --- | --- | --- | --- |
| (a) per-forward host overhead in eager vLLM steps | small (few eager steps) | dominant (~3-6 s, inferred) | host-side only (strict GEMM/RoPE are SM90-only) |
| (a') per-decode-step eager LM head / sampler / logp | part of +2.13 s (inferred) | part of rollout | host-side only |
| (b) deterministic TP all-reduce | ~1.3 s of 4.18 s (measured kernel time) | small | yes (kernel, 2-4 GPUs) |

The async gap is the larger one and is dominated by (a); the sync gap has (b) as its largest
single measured item. Both are implemented; the ordering is recorded in DECISIONS.md.
