# Task 22 H100 A/B, round 2: the async repeat

Source: results branch `handoff/h100-rfc872-t22-strict-perf-results-20261201` @ `216580aa4`, folder
`h100-handoff/rfc872-t22-strict-perf-20261201-results-r2/`. Round 1 is the folder next to it (`0fa6d97de`,
analysed in [`../h100/ASYNC-ANALYSIS.md`](../h100/ASYNC-ANALYSIS.md)).

- **Runs.** YB2 (strict before, `75d229a58`), then YA2 (strict after, round 1 + #907). Round 1 ran after
  first, so this round ran before first.
- **Setup.** Same 2 × 4 H100 allocation, same flags as round 1's async runs: `--mode async --arms rlkernel
  --max-offpolicyness 1 --steps 10`, first step skipped.
- **Build.** Both trees rebuilt with round 1's `_C` hashes.
- **Gate.** Both runs TRUSTED. 0 same-version mismatching tokens in both: 497,274 same-version tokens
  compared in YA2 and 524,298 in YB2.

Per-step values come from `data/r2/runs/<run>/run/perf.json`. The recompute split comes from the runs'
`trainer.log` via `recompute_split.py` (`data/recompute-split.json`). The chart and every number below come
from `make_h100_async_r2_chart.py data task22-h100-async-r2.png`.

## As recorded

| async, mean of steps 2-10 | fused native (round 1) | strict before (YB2) | strict after (YA2) | after / before |
| --- | ---: | ---: | ---: | ---: |
| actor train (s) | 5.36 | 6.93 | 6.24 | 0.901× |
| recompute logp, timer (s) | 2.40 | 2.95 | 3.09 | 1.048× |
| recompute forward (s) | 1.61 | 2.21 | 1.94 | 0.877× |
| rollout wait (s) | 4.61 | 7.21 | 6.90 | 0.957× |
| update_weights (s) | 3.14 | 3.04 | 2.85 | 0.937× |
| step (s) | 16.36 | 21.07 | 20.02 | **0.950×** |

Round 1's YA stall did not come back. No update_weights in YA2 or YB2 is above 5.7 s, and neither run logs a
`Read timed out`. The phases stayed in step: in both runs, every odd step waited for a full rollout and
every even step used a prefetched batch.

## Recompute: 1.048× by the timer, 0.877× in the forward

AReaL's `recompute_logp` timer covers more than the forward. It also covers the host work before it:
fetching and packing the batch. `recompute_split.py` splits it at Megatron rank 0's `#microbatch` log line.

| recompute, s per step | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YA2 timer | 2.85 | 2.61 | 2.88 | 2.57 | 2.69 | 2.56 | **6.41** | 2.54 | 2.70 |
| YA2 forward | 1.98 | 1.96 | 1.98 | 1.92 | 1.90 | 1.92 | 1.94 | 1.91 | 1.90 |
| YA2 before the forward | 0.88 | 0.65 | 0.91 | 0.65 | 0.79 | 0.64 | **4.46** | 0.63 | 0.80 |
| YB2 forward | 2.25 | 2.22 | 2.23 | 2.19 | 2.18 | 2.21 | 2.21 | 2.20 | 2.17 |

- **The outlier is host time before the forward.**
  - In YA2 step 8, step 7 ends at 01:54:47.5.
  - The forward's first micro-batch log line appears at 01:54:52.8.
  - Nothing else is logged in between, in the trainer, actor, rollout or data-service logs.
  - Of the 5.2 s in between, 0.7 s is the rollout wait. The other 4.46 s fall inside the recompute timer,
    before the forward. In every other step of all five async runs this part takes 0.6-1.2 s.
- **The forward itself is unchanged.** It took 1.94 s, like the steps around it.
- **Leaving out step 8,** YA2's timer mean is 2.68 s (0.907× of YB2). That is the same ratio as round 1.
- **Forward only, the ratio repeats.** After / before is 0.876× in round 1 and 0.877× in round 2.
  - The difference is −0.27 s per call.
  - That matches the −0.28 s per recompute call of the deterministic all-reduce in the sync profile
    (0.87 → 0.59 s).
- **The batch fetch is not on a #907 path.** #907 changes the all-reduce schedule and the eager entry
  points of strict ops.

## update_weights by phase

| update_weights (s) | strict before | strict after | fused native |
| --- | ---: | ---: | ---: |
| waited for rollout, round 2 | 1.91 (YB2) | 1.91 (YA2) | |
| waited for rollout, round 1 | 1.96 (YB) | 1.92 (YA, without the step-3 stall) | 1.92 |
| prefetched batch, round 2 | 3.94 (YB2, 3.08-5.65) | 3.60 (YA2, 2.12-4.68) | |
| prefetched batch, round 1 | 3.64 (YB, 2.54-4.35) | 4.67 (YA, 2.41-5.84) | 4.12 (2.14-7.23) |
| prefetched batch, both rounds | 3.79 ± 0.91 (n = 10) | 4.13 ± 1.23 (n = 10) | |

- **No arm effect.**
  - Updates that hit an idle engine take 1.9 s in every run.
  - In prefetched steps, after was the slower arm in round 1 (+1.03 s) and the faster arm in round 2
    (−0.34 s).
  - Pooled, the gap is 0.34 s, against a standard deviation of 0.9 to 1.2 s inside each arm.
  - Fused native (4.12 s) sits between the two.
- **The spread is the same in every arm.** These updates first pause generation that is still in
  flight. Their time varies from step to step in every arm, fused native included.
- **No #907 path.** As round 1's analysis showed, #907 has no code on AReaL's weight-update path:
  - the NCCL broadcast over `update_weight_group`;
  - vLLM's weight load;
  - the `rollout_complete` HTTP callback.

## Step time

| async step (s) | strict before | strict after | after / before |
| --- | ---: | ---: | ---: |
| round 2, mean of steps 2-10 | 21.07 | 20.02 | 0.950× |
| round 2, steps 3-10 (four full cycles) | 21.80 | 20.65 | 0.947× |
| round 2, steps 7-10 (last two cycles) | 21.73 | 20.87 | 0.961× |
| round 1, mean of steps 2-10, as recorded | 20.86 | 22.65 | 1.086× |
| round 1, steps 7-10 | 21.59 | 21.20 | 0.982× |
| both rounds, mean of steps 2-10, as recorded | 20.96 | 21.34 | 1.018× (round 1's 57 s step included) |
| both rounds, steps 7-10 | 21.66 | 21.03 | 0.971× |

### Round 2 by phase

- **Waited steps** (odd): 28.73 → 26.90 s (−1.83 s).
  - Train: −0.69 s.
  - Recompute forward: −0.27 s.
  - Rollout wait: 16.22 → 15.34 s (−0.88 s). Round 1's before run also waited 16.12 s in these steps.
- **Prefetched steps** (even): 14.94 → 14.52 s.
  - Step 8 includes the 4.5 s fetch outlier.
  - Without step 8, YA2's prefetched steps average 14.08 s.

The shorter rollout wait is observed, not explained. Sync rollout was unchanged (13.80 vs 13.93 s), and
these runs have no rollout profile. It is not counted as a #907 gain.

## Against fused native

There is one fused-native async run (YN, round 1), so every native ratio compares across rounds.

| async step / fused native | strict before | strict after |
| --- | ---: | ---: |
| round 2, mean of steps 2-10 (vs 16.36 s) | 1.29× | 1.22× |
| round 2, steps 7-10 (vs 16.57 s) | 1.31× | 1.26× |
| round 1, mean of steps 2-10, as recorded | 1.27× | 1.38× |
| round 1, steps 7-10 | 1.30× | 1.28× |

## Conclusion

- **The zero-mismatch gate holds** in all four async strict runs: 0 same-version mismatches.
- **The training-side gain repeats exactly.** Actor train is 0.905× and 0.901×; the recompute forward is
  0.876× and 0.877×. These are the same ratios as in sync (0.90×, 0.91×).
- **Async step: 0.950× in round 2.**
  - The clean comparison is the last two cycles, steps 7-10: 0.98× and 0.96×, so 0.97× over both rounds.
  - Round 1's recorded 1.086× came from one 30 s callback timeout in AReaL's controller. It did not
    repeat.
  - Both rounds averaged as recorded give 1.018×, because that one 57 s step is included.
- **update_weights does not depend on the arm.** It is 1.9 s on an idle engine; in prefetched steps it is
  a 0.34 s pooled gap within a spread of about 1 s, with the sign flipping between rounds.
- **Async stays rollout-bound.** Strict after is 20.0 s per step against 16.4 s for fused native. The
  rollout gap is the follow-up named in the PR's Status.
