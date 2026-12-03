# Task 22 H100 A/B: the async row

Source: results branch `handoff/h100-rfc872-t22-strict-perf-results-20261201` @ `0fa6d97de`. Runs YA
(strict after), YB (strict before), YN (fused native); async, `--max-offpolicyness 1`, 10 steps, step 1
skipped. One run per arm. Per-step values come from `data/runs/<run>/run/perf.json`; log lines were read
from the runs' `trainer.log` and `fileroot/**/rollout.log` on the results branch.

## As recorded

| async, mean of steps 2-10 | fused native | strict before | strict after | after / before |
| --- | ---: | ---: | ---: | ---: |
| actor train (s) | 5.36 | 6.87 | 6.22 | 0.905× |
| recompute logp (s) | 2.40 | 2.97 | 2.70 | 0.907× |
| rollout wait (s) | 4.61 | 7.17 | 5.92 | 0.825× |
| update_weights (s) | 3.14 | 2.89 | 6.78 | 2.348× |
| step (s) | 16.36 | 20.86 | 22.65 | **1.086× (slower)** |

## What the update_weights row is made of

`perf.json` per step, strict after (YA):

| step | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rollout wait (s) | 0.00 | 15.45 | 0.49 | 5.16 | 0.53 | 15.40 | 0.50 | 15.70 | 0.00 |
| update_weights (s) | 5.33 | **31.96** | 2.41 | 1.97 | 5.84 | 1.89 | 4.95 | 1.89 | 4.82 |
| step (s) | 15.63 | **57.18** | 12.66 | 17.05 | 16.58 | 27.08 | 15.71 | 27.13 | 14.87 |

1. **One stall of 30 s at step 3.** In YA's `trainer.log`, the weight update starts at 22:12:20.66
   and the rollout engine pauses in 0.0 s (22:12:20.76). Then nothing happens on the rollout node
   until 22:12:50.8. At that point four `rollout_complete` HTTP callbacks from the rollout engine to
   AReaL's controller fail with `Read timed out`, 30 s after the pause. The weight buckets arrive
   only after that and take about 2 s (22:12:50.8 to 22:12:52.6), as in every other update. During
   the stall the engine showed 0 running and 0 waiting requests, so the GPUs were idle. This timeout
   appears in no other run of this allocation (10 runs) and in none of the 16 runs of the round-1
   re-run (`117f44793`).
2. **Without that step, `update_weights` depends on the step's phase, not on the arm.** In async, a
   step either waited for a full rollout (rollout wait about 15 s) or used a batch that was prefetched
   while it trained (rollout wait under 1 s).
   - **Waited for a full rollout:** the weight update hits an idle engine and is pure transfer. It
     takes 1.92 s in YA (steps 5, 7, 9), 1.96 s in YB and 1.92 s in YN. The sync runs, which always
     update an idle engine, show the same: 1.92 vs 1.94 s (SA vs SB), 1.93 vs 1.90 s (SA2 vs SB2).
   - **Prefetched batch:** the update must first pause generation that is still in flight, and the
     transfer starts only after that. In YA's step 2, the pause ends at 22:11:51.4 and the buckets
     arrive from 22:11:52 to 22:11:55.5. These steps take 4.67 s in YA (5 steps), 3.64 s in YB and
     4.11 s in YN, with a spread of 2.1 to 7.2 s inside each arm. Native sits between the two strict
     arms, and five samples per arm cannot separate them.
3. **The stall also shifted YA's phase.** While the trainer waited 30 s, generation went on, so
   steps 4 to 6 found most of their batch ready (rollout wait 0.49 / 5.16 / 0.53 s). That is why the
   rollout-wait mean drops to 0.825×. It is not a faster rollout.

## Is #907 on the weight-update path?

No.
- #907 changes `csrc/cuda/collectives/deterministic_collective.cu`,
  `rl_engine/distributed/algorithms/collectives.py` (all-reduce schedule), `rl_engine/utils/eager_dispatch.py`
  and the eager entry points of the strict RMSNorm, packed FFN and SM90 GEMM ops.
- AReaL's weight update gathers the Megatron weights and broadcasts them to vLLM over its own NCCL
  group (`update_weight_group`), then vLLM loads them. Neither step calls the deterministic
  all-reduce or a strict custom op.
- RL-Kernel's only hook in vLLM's weight update (`_patch_rocm_weight_cache_refresh`) is ROCm-only.
  It returns early on CUDA, and #907 does not touch it.
- The 30 s wait sits in AReaL's HTTP control path (rollout engine to controller callback), which
  #907 does not touch either.

## Comparable async numbers

| async step (s) | fused native | strict before | strict after | after / before |
| --- | ---: | ---: | ---: | ---: |
| mean of steps 2-10, as recorded | 16.36 | 20.86 | 22.65 | 1.086× |
| mean of steps 2-10 without step 3 | 15.86 | 19.92 | 18.34 | 0.921× (biased low: the stall let rollout run ahead) |
| last two full cycles, steps 7-10 | 16.57 | 21.59 | 21.20 | 0.982× |

Async steps alternate between a "waited" and a "prefetched" step, so whole two-step cycles are the
comparable unit. Steps 7 to 10 are the last two cycles and come after YA's phase had settled again.

## Conclusion

- The training-side gain holds in async: train 0.905× and recompute 0.907×, the same as in sync.
- The recorded async step regression (1.086×) comes from one 30 s HTTP callback timeout in AReaL's
  controller, on a path #907 does not touch.
- On comparable steps, the async step is 0.98× of round 1. That gain is small because async steps are
  rollout-bound.
- One run per arm cannot rule out a smaller effect on the prefetched-phase weight updates (4.67 vs
  3.64 s, native 4.11 s). A repeat of the async pair would settle it: YA2/YB2 in the same package,
  about 40 min on the 2 x 4 H100 holder (tier D took 54 min for three runs).
