# AReaL x RL-Kernel: CUDA graph validation and training-side round 1

Train/rollout consistency and performance of the AReaL integration
([docs](../../../docs/integrations/orchestrators/areal/README.md)) on Qwen3-8B /
GSM8K, followed by a first optimization round of the RL-Kernel arm's
training-side cost. Machine-readable numbers are in [`results.json`](results.json);
the run artefacts behind every table are listed under [Raw data](#raw-data).

## Summary

All timing below comes from one joint re-run: every arm in one layout and one
allocation, gated run by run (see [Measurement](#measurement)). It replaces the
timing of the earlier runs, which were biased by a placement effect; their
consistency results still hold ([Earlier measurement](#earlier-measurement-superseded-timing)).

- **Consistency.** The RL-Kernel arm is bitwise consistent in every run, before
  and after round 1:
  - in sync mode, 0 of 1,260,212 compared tokens mismatch, and max abs diff is 0;
  - in async mode, 0 of 528,199 same-version tokens mismatch.
  With the same metrics, native AReaL has 62.3% of its tokens differing in sync
  mode (787,694 of 1,265,340), and 64% of its same-version tokens in async mode.
- **Round 1 vs before**, sync, 10 steps:
  - actor train drops from 11.78 to 6.85 s/step, 0.58x [0.57x, 0.59x];
  - recompute logp drops from 5.90 to 2.83 s/step, 0.48x [0.47x, 0.49x];
  - the end-to-end step drops from 35.05 to 26.16 s, 0.75x [0.74x, 0.76x];
  - vLLM graph capture drops from 25 to 19 s.
- **Round 1 vs native.** The fair baseline is native AReaL with Megatron RoPE
  fusion (`apply_rope_fusion`, Transformer Engine's fused THD kernel;
  `verify run --native-rope-fusion`). Fusion alone makes native train 0.66x and
  recompute 0.54x of stock native. Against it, RL-Kernel round 1 is slower:
  - actor train 1.27x [1.25x, 1.28x] (6.85 vs 5.41 s/step);
  - recompute logp 1.25x [1.24x, 1.27x];
  - end-to-end step 1.19x [1.17x, 1.22x] (26.16 vs 21.98 s).
  Against stock native (unfused RoPE), round 1 trains 0.83x and its step is 0.97x.
- **Rollout.** The RL-Kernel rollout takes 1.16x to 1.18x the time of native
  (13.68 vs 11.55 to 11.76 s/step). Round 1 sped it up by 6% over before.
- **Async** (max off-policyness 1). The step is bound by rollout, not training:
  - native takes 16.97 s with unfused RoPE and 16.52 s with fused RoPE;
  - RL-Kernel takes 20.58 s before and 20.90 s after round 1, 1.02x [0.79x, 1.25x],
    although round 1 cuts its actor train time to 0.59x;
  - RL-Kernel round 1 is 1.26x [1.14x, 1.36x] of fused native.
- **Where the gap is.** In the profiles, RoPE and attention take almost no time
  in either fused native or RL-Kernel round 1. Fused native has no deterministic
  all-reduce; in RL-Kernel round 1 it is the largest range, 2.16 s of the 14.62 s of
  GPU kernel time in a profiled train call. Fused native takes 11.63 s for the
  same call.
- [Figures](#figures) summarise these results.

## Setup

| item | value |
| --- | --- |
| model / data | Qwen3-8B, BF16; GSM8K |
| hardware | 2 nodes x 4 H100 (SM90); Megatron TP4 actor on one node, vLLM TP4 rollout on the other |
| software | AReaL 2.1.1 (unmodified), vLLM 0.19.1, megatron-core 0.19.0, Transformer Engine 2.11.0, flash-attn-4 4.0.0b14 |
| launch | `verify run --nodes 2 --gpus 4 --scheduler ray --vllm-execution graph` |
| vLLM graphs | `--optimization-level 0`, `cudagraph_mode=FULL_DECODE_ONLY`, capture sizes 1..128 |
| timing | `timeperf/*` steady-state means over 10 steps, first step skipped; paired bootstrap 95% CI over steps paired by index (same seed and data order) |

The hardware has no eight-GPU node, so weight sync and NCCL traffic cross the
inter-node network. Absolute `update_weights`, startup and end-to-end times are
therefore not comparable with a single eight-GPU node. Native vs RL-Kernel
comparisons on the same topology remain valid.

Environment notes for reproducing:

- Megatron needs Transformer Engine, which was built from source against
  CUDA 12.9.
- vLLM's bundled FA4 CuTe lacks `return_lse`, so the `flash-attn-4` wheel was
  installed instead.
- vLLM's `ApplyRotaryEmb` imports `flash_attn.ops.triton.rotary`, so that module
  was copied unchanged from flash-attention v2.8.3 for the native arm.
- On multi-node runs:
  - set `AREAL_ALLOW_DEFAULT_ADMIN_KEY=1` and `RLK_AREAL_WORKERS_READY_TIMEOUT=300`;
  - unset `SLURM_*` before starting Ray and the trainer, because `SLURM_PROCID`
    overrides AReaL's worker index.

## Measurement

The joint re-run (2026-11-29) ran every arm in one allocation of 2 x 4 H100:

- **Layout.**
  - Each run is one arm on a fresh Ray cluster.
  - The Ray head and the driver run on node A, and the Ray worker on node B. Every
    Slurm step gets the node's full CPUs.
  - The actor is pinned to node A with a Ray custom resource
    (`RLK_AREAL_RAY_ROLE_RESOURCES`), so vLLM runs on node B.
  - The driver starts from its output directory, and `CUDA_HOME` is not exported.
- **Two RL-Kernel builds.** Round 1 runs at the PR's code. The "before" arm runs
  the same revision with round 1's source changes reverted: attention, RoPE, GEMM,
  logp and runtime, and the FA4 JIT cache. Both builds use one compiled `_C`.
- **Gate.** A `check.json` per run accepts a run only if all of these hold:
  - the trainer exited 0, with one `stats.jsonl` row per step;
  - the actor ran on node A and vLLM on node B, according to process snapshots of
    both nodes;
  - every snapshotted process imports `rl_engine` and loads `_C` from the expected
    build;
  - fused-RoPE runs log the TE fused THD path on all 4 actor ranks, and other
    native runs log no fusion lines;
  - RL-Kernel has 0 mismatching tokens (sync) or 0 same-version mismatching tokens
    (async).
- **Result.** All 16 runs passed the gate.
- **Noise.**
  - Repeating a run changes actor train by 1.0%, both for stock native (8.24 vs
    8.32 s/step) and for fused native (5.41 vs 5.35 s/step).
  - The end-to-end step stays within 0.3%.
  - Actor on vs off the driver's node changes actor train by +1.1%
    [1.00x, 1.01x] (4 steps each).
- **Profiles.** Four extra runs of 4 steps profile actor version 3 on rank 0.
  Their timing includes the profiler, so they are not used for timing.

The runbook, gate and queue are in `h100-handoff/areal-rerun-20261129/`
(revision [`75d229a58`](https://github.com/fusheng-ji/RL-Kernel/tree/75d229a58275385f072b2a5944405d7b7c9820e0/h100-handoff/areal-rerun-20261129)).

## Results: sync (10 steps)

| metric | native | native, fused RoPE | RL-Kernel before | RL-Kernel round 1 |
| --- | ---: | ---: | ---: | ---: |
| actor train (s/step) | 8.24 | 5.41 | 11.78 | **6.85** |
| recompute logp (s/step) | 4.20 | 2.26 | 5.90 | **2.83** |
| end-to-end step (s) | 26.99 | 21.98 | 35.05 | **26.16** |
| rollout (s/step) | 11.76 | 11.55 | 14.58 | 13.68 |
| rollout tokens/GPU/s | 2,681.6 | 2,758.0 | 2,168.5 | 2,297.3 |
| weight update (s/step) | 1.92 | 1.91 | 1.93 | 1.94 |
| startup (s) | 439 | 433 | 492 | 480 |
| vLLM graph capture, sizes 1..128 | 7 s | 7 s | 25 s | 19 s |
| consistency | 62.3% of tokens differ | 63.2% differ | PASS, 0 mismatch | PASS, 0 mismatch |

Ratios with paired 95% CIs:

| metric | round 1 / before | round 1 / native | round 1 / native, fused RoPE | native fused / native |
| --- | ---: | ---: | ---: | ---: |
| actor train | 0.58x [0.57, 0.59] | 0.83x [0.82, 0.84] | 1.27x [1.25, 1.28] | 0.66x [0.65, 0.66] |
| recompute logp | 0.48x [0.47, 0.49] | 0.67x [0.66, 0.68] | 1.25x [1.24, 1.27] | 0.54x [0.53, 0.54] |
| end-to-end step | 0.75x [0.74, 0.76] | 0.97x [0.95, 0.98] | 1.19x [1.17, 1.22] | 0.81x [0.81, 0.82] |
| rollout | 0.94x [0.93, 0.95] | 1.16x [1.13, 1.19] | 1.18x [1.14, 1.23] | 0.98x [0.96, 1.00] |
| weight update | 1.00x [1.00, 1.01] | 1.01x [1.00, 1.01] | 1.01x [1.01, 1.02] | 1.00x [0.99, 1.00] |

- Both native columns run with `--native-observe`, which adds the consistency
  metrics. It does not change native numerics or timing: the 4-step native runs
  without it took 8.17 to 8.26 s/step for actor train.
- RL-Kernel compared 1,260,212 tokens in round 1 and 1,265,600 before, with 0
  mismatching and max abs diff 0 in both.

## Results: async (max off-policyness 1, 10 steps)

`verify run --mode async --max-offpolicyness 1`, one arm per run. AReaL reports
no separate rollout time in async mode.

| metric | native | native, fused RoPE | RL-Kernel before | RL-Kernel round 1 |
| --- | ---: | ---: | ---: | ---: |
| actor train (s/step) | 8.25 | 5.38 | 11.76 | **6.91** |
| recompute logp (s/step) | 4.36 | 2.38 | 6.00 | **2.97** |
| end-to-end step (s) | 16.97 | 16.52 | 20.58 | **20.90** |
| weight update (s/step) | 1.97 | 3.38 | 1.94 | 2.85 |
| vLLM graph capture | 8 s | 7 s | 24 s | 19 s |
| same-version tokens that differ | 127,885 of 199,010 | 304,930 of 482,419 | 0 of 128,748 | 0 of 528,199 |

| metric | round 1 / before | round 1 / native | round 1 / native, fused RoPE | native fused / native |
| --- | ---: | ---: | ---: | ---: |
| actor train | 0.59x [0.58, 0.59] | 0.84x [0.83, 0.85] | 1.29x [1.28, 1.29] | 0.65x [0.65, 0.66] |
| recompute logp | 0.50x [0.48, 0.52] | 0.68x [0.66, 0.71] | 1.25x [1.23, 1.28] | 0.54x [0.53, 0.56] |
| end-to-end step | 1.02x [0.79, 1.25] | 1.23x [1.02, 1.48] | 1.26x [1.14, 1.36] | 0.97x [0.86, 1.12] |

- The async step does not follow the training time:
  - native takes the same time with and without fusion;
  - RL-Kernel takes the same time before and after round 1.
  The step waits for rollout. In the sync runs, the RL-Kernel rollout is about
  1.2x the native rollout, which matches the gap between the async steps
  (20.9 vs 17.0 s).
- Weight update in async mode varies from step to step (CIs up to [1.12x, 1.90x])
  and is not attributed here.
- The RL-Kernel arm passes in both builds. Its other mismatching tokens are all
  stale, generated under the previous weight version: 499,765 of 1,269,944 before,
  320,633 of 1,280,473 in round 1.

## Native consistency with the same metrics

`verify run --native-observe` turns on the consistency metrics (observe mode) for
the native sync arm. Async native arms always observe. Observe mode only records
the metrics; numerics and the training path are unchanged.

| step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native: tokens with train logp != rollout logp (%) | 64.5 | 64.7 | 61.0 | 64.5 | 65.4 | 61.1 | 60.5 | 61.1 | 58.9 | 60.6 |
| native, fused RoPE (%) | 64.3 | 63.9 | 60.6 | 64.8 | 65.8 | 62.3 | 62.1 | 62.3 | 61.9 | 64.3 |
| RL-Kernel round 1 (%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- **Totals.**
  - Native: 787,694 of 1,265,340 tokens differ (62.3%). The mean abs diff is
    about 0.011 per step, and the max is 1.43.
  - Native with fused RoPE: 806,236 of 1,274,889 (63.2%), max 1.41.
  - The repeats give 63.1% and 65.1%.
- **What fusion changes.** RoPE fusion changes how fast native trains, not how
  consistent it is.

## Round 1: where the time went

`verify run --profile-steps 3` profiled actor version 3 on rank 0. The tables
show the GPU span of each `rlk::*` range in seconds.

- The ranges cover forward entry points only. Backward kernels run in the
  autograd engine, outside them.
- CUPTI inflates paths that launch many small kernels, so read the numbers as
  directions.

Recompute logp (`forward_batch`):

| bucket | native | native, fused RoPE | RL-Kernel before | RL-Kernel round 1 |
| --- | ---: | ---: | ---: | ---: |
| GPU kernel time, sum | 7.38 | 3.81 | 9.89 | 5.97 |
| `rlk::attention` (324 calls) | 0.18 | 0.05 | 1.97 | 0.04 |
| `rlk::rope` (648 calls) | 2.96 | 0.02 | 1.29 | 0.07 |
| `rlk::mlp` (324 calls) | 0.75 | 0.75 | 0.60 | 0.61 |
| `rlk::lm_head` (9 calls) | 0.13 | 0.13 | 0.26 | 0.20 |
| `rlk::det_collective.all_reduce` (648 calls) | - | - | 0.86 | 0.86 |

Actor train (`train_batch`):

| bucket | native | native, fused RoPE | RL-Kernel before | RL-Kernel round 1 |
| --- | ---: | ---: | ---: | ---: |
| GPU kernel time, sum | 16.13 | 11.63 | 21.52 | 14.62 |
| `rlk::attention` (324 calls) | 0.19 | 0.06 | 3.02 | 0.04 |
| `rlk::rope` (648 calls) | 3.33 | 0.02 | 1.62 | 0.07 |
| `rlk::mlp` (324 calls) | 0.76 | 0.76 | 0.60 | 0.61 |
| `rlk::lm_head` (9 calls) | 0.13 | 0.13 | 0.26 | 0.20 |
| `rlk::det_collective.all_reduce` (1629 calls) | - | - | 2.17 | 2.16 |

- **Before round 1.** Attention and RoPE were the largest RL-Kernel ranges:
  - attention launched FA4 once per group of equal-length packed sequences, with
    copies and host syncs in between;
  - RoPE built positions on the CPU, sequence by sequence, with `.item()` syncs.
  Round 1 brings attention from 3.02 to 0.04 s and RoPE from 1.62 to 0.07 s per
  train call.
- **Native RoPE.** Stock Megatron runs RoPE unfused on THD inputs: 3.33 s per
  train call. With `apply_rope_fusion`, the same work takes 0.02 s.
- **What remains in RL-Kernel round 1.** Its train call takes 3.0 s more GPU time
  than fused native's. The largest RL-Kernel-only range is the deterministic TP
  all-reduce, at 2.16 s. Most of the rest lies outside the forward ranges, in
  backward. The all-reduce, like the deterministic GEMM, is part of the
  consistency contract.
- **Earlier profiles.** The profiles of the earlier runs showed native RoPE at
  18-20 s. Those runs were in the slow placement and are superseded by these.

## Round 1: changes

Each change keeps the numerical path identical. GPU tests in
`tests/integrations/orchestrators/areal/test_areal_strict_fastpaths_gpu.py`
compare the new and old paths bit for bit on SM90.

1. **Packed attention in one FA4 varlen launch** (CP=1, CUDA).
   - All packed sequences go to `flash_attn_varlen_func` with `cu_seqlens`,
     `deterministic=True`, `num_splits=1` and `pack_gqa`.
   - Output, LSE and dq/dk/dv are bitwise equal to the per-length batched
     launches, also for strided Q/K/V views of a fused QKV buffer and lengths
     up to 2,900. Forward plus backward of one layer with 25 packed sequences
     takes 0.72 ms instead of 13.6 ms.
   - `cu_seqlens` is cached per packing. Training precompile also builds the
     varlen kernels.
   - Other configurations keep the grouped path.
2. **RoPE positions on the GPU.**
   - Positions are built once per `cu_seqlens` and cached.
   - The bounds check is `torch._assert_async`, so there is no host sync.
   - The positions are the same integers as before, and the kernel and tables
     are unchanged.
3. **Shared RoPE tables and a token-major fast path.**
   - `inv_freq` and cos/sin are computed once per (theta, dim), shared across
     layers, and never rebuilt during graph capture.
   - vLLM's token-major `[T, H, D]` input calls `rope_apply_sm90` as
     `[T*H, D]` with a per-head repeat-interleaved table. The kernel works per
     row, so each row reads the same cos/sin as on the head-major path. This is
     bitwise equal at 1, 7, 128 and 2,048 tokens.
4. **Temperature 1.0 skips the fp32 logits scale** in logp forward and backward.
   Multiplying by 1.0 is the identity.
5. **Execute evidence memo.** Provenance with an identical signature is computed
   once. This change does not touch numerics.
6. **Deterministic GEMM without grad** calls `det_gemm_linear` directly, which is
   the same `torch.mm`, instead of going through the autograd Function. The route
   report is emitted once.
7. **Persistent FA4 CuTe JIT cache** on the RL-Kernel arm. It loads the same
   compiled kernels and saves about 5 s of vLLM init.
8. **Opt-in profiler** (`--profile-steps`, `RLK_AREAL_PROFILE_STEPS`).

## Figures

Generated by [`make_figures.py`](make_figures.py) from the files under
[`runs/`](runs) (`python make_figures.py`, needs matplotlib). Timing, consistency
and attribution come from the joint re-run.

Time per RL step, broken down by phase:

![time per RL step](figures/step_breakdown.png)

Actor train and recompute logp per step in sync mode. Step 0 includes warm-up
and is excluded from the means:

![per-step train and recompute times](figures/per_step_times.png)

Train/rollout consistency in sync mode, per step:

![sync consistency](figures/consistency_sync.png)

Async consistency. Only tokens generated under the current weight version must
match bitwise:

![async consistency](figures/consistency_async.png)

Profiler attribution of the training-side GPU time (one profiled step, rank 0):

![profiler attribution](figures/attribution.png)

vLLM graph capture (joint re-run) and single-GPU decode step (probe):

![vLLM capture and decode](figures/vllm_probe.png)

## vLLM graph capture: 25 s vs 7 s

Single-GPU probe: Qwen3-8B, TP1, batch 128, 128 prompt and 128 generated tokens.

| arm | graph capture | graph decode (ms/step) | eager decode (ms/step) | prefill (s) |
| --- | ---: | ---: | ---: | ---: |
| native | 6 s | 13.11 | 23.79 | 0.402 |
| RL-Kernel before | 22 s | 15.66 | 87.39 | 0.544 |
| RL-Kernel round 1 | 17 s | 14.58 | 69.53 | 0.538 |

Capture runs full forwards for every batch size, so its time is roughly the
number of forwards times the per-forward host cost; GPU time is a small part of
it. The large gap between eager and graph decode shows the same host cost.

Round 1 removed part of it: per-layer provenance work, table construction
during capture, the head-major transposes in RoPE, and the autograd wrapper
around no-grad GEMMs. The 6.5 s FA4 decode-kernel compile happens during vLLM's
profile run, not during capture, and the persistent cache removes it from
later runs.

A cProfile of vLLM init attributes what remains, about 12 s in the multi-node
run:

- **cuBLASLt heuristics.** PyTorch queries heuristics on every deterministic
  GEMM call, which costs about 77 µs of host time per call versus about 47 µs on
  the cuBLAS path. The GEMM is part of the consistency contract, so this was left
  unchanged.
- **FA4 CuTe Python dispatch.** Each `_flash_attn_fwd` call spends 0.1 ms or more
  on argument checks, compile-key hashing and DSL dispatch.
- **RL-Kernel wrappers.** FFN, attention, strict RMSNorm and row-parallel Python
  wrappers, and `torch.library` custom-op dispatch.

## Earlier measurement (superseded timing)

The first runs (baseline S2-S5 and round 1) measured consistency and timing in one
allocation, with the actor on the driver's node. In that allocation, the actor ran
much slower: native actor train took 38.47 s/step, against 8.24 s/step in the joint
re-run. Native also ran without RoPE fusion. Their **timing is superseded** by the
joint re-run above. Their **consistency results still hold**, because consistency
does not depend on speed:

| stage | config | verdict | compared tokens | mismatching | max abs diff |
| --- | --- | --- | ---: | ---: | ---: |
| S2 | smoke, graph | PASS | 8,192 | 0 | 0 |
| S3 | sync, graph | PASS | 1,255,011 | 0 | 0 |
| S4 | async, graph | PASS | 129,431 same-version | 0 same-version | - |
| S5 | sync, eager | PASS | 1,264,929 | 0 | 0 |
| round 1, S3 | sync, graph | PASS | 1,264,805 | 0 | 0 |
| round 1, S4 | async, graph | PASS | 129,234 same-version | 0 same-version | - |

- In the baseline S5 run, CUDA graphs made the RL-Kernel rollout 7.4x faster than
  eager (12.91 vs 95.25 s/step). The rollout ran on the node without the actor,
  but this comparison was not repeated in the joint re-run.
- The native arm was REPORT_ONLY: in sync mode, max abs diff was 2.0-3.0; in async
  mode, 84,056 of 129,764 same-version tokens differed.

<details>
<summary>Superseded timing tables of the earlier runs</summary>

### Baseline (before round 1)

Consistency (RL-Kernel arm):

| stage | config | verdict | compared tokens | mismatching | max abs diff |
| --- | --- | --- | ---: | ---: | ---: |
| S2 | smoke, graph | PASS | 8,192 | 0 | 0 |
| S3 | sync, graph | PASS | 1,255,011 | 0 | 0 |
| S4 | async, graph | PASS | 129,431 same-version | 0 same-version | - |
| S5 | sync, eager | PASS | 1,264,929 | 0 | 0 |

- In S4, the RL-Kernel arm has 494,321 mismatching tokens in total. All of them
  are stale samples, generated under an older weight version.
- The native arm is REPORT_ONLY:
  - in sync mode, max abs diff is 2.0-3.0;
  - in async mode, it has 84,056 same-version mismatches out of 129,764
    same-version tokens.

Performance (s/step):

| arm | rollout | recompute logp | train | end-to-end | graph capture |
| --- | ---: | ---: | ---: | ---: | ---: |
| native, graph (S3) | 10.28 | 18.08 | 38.47 | 72.67 | 7 s |
| RL-Kernel, graph (S3) | 12.91 | 25.82 | 48.48 | 93.26 | 25 s |
| native, eager (S5) | 26.91 | 18.01 | 37.58 | 88.22 | - |
| RL-Kernel, eager (S5) | 95.25 | 25.63 | 47.64 | 174.84 | - |
| native, async graph (S4) | - | 18.01 | 37.73 | 61.82 | 8 s |
| RL-Kernel, async graph (S4) | - | 24.36 | 44.81 | 75.04 | 25 s |

CUDA graphs made the RL-Kernel rollout 7.4x faster than eager. The RL-Kernel
arm was still 28% slower end to end than native with graphs on both arms. The
largest gaps were recompute logp (+43%), train (+26%) and graph capture
(25 s vs 7 s), which are the targets of round 1.

### Round 1, sync (S3, 10 steps)

| metric | native | RL-Kernel before | RL-Kernel round 1 | round 1 / before | round 1 / native |
| --- | ---: | ---: | ---: | ---: | ---: |
| actor train (s/step) | 38.47 | 48.48 | 13.24 | 0.27x [0.26, 0.29] | 0.34x [0.34, 0.35] |
| recompute logp (s/step) | 18.08 | 25.82 | 6.59 | 0.26x [0.24, 0.27] | 0.36x [0.36, 0.37] |
| end-to-end step (s) | 72.67 | 93.26 | 39.05 | 0.42x [0.40, 0.44] | 0.54x [0.53, 0.55] |
| rollout (s/step) | 10.28 | 12.91 | 13.24 | 1.03x [1.00, 1.06] | 1.29x [1.22, 1.34] |
| rollout tokens/GPU/s | 3,102.5 | 2,423.5 | 2,383.2 | 0.98x | 0.77x |
| weight update (s/step) | 2.68 | 2.62 | 2.60 | 0.99x | 0.97x |
| startup (s) | 728 | 849 | 662 | | |
| graph capture | 7 s | 25 s | 19 s | | |

- Consistency for round 1: PASS, with 1,264,805 tokens compared, 0 mismatching
  and max abs diff 0. Both profiled runs (4 steps each) also PASS with 0
  mismatches.
- The native and RL-Kernel-before columns come from the baseline run. Profiled
  steps include profiler post-processing and are not used for timing.
- vLLM's logged "generation throughput" is a coarse periodic sample and is not
  used. Rollout tokens/GPU/s is the reliable rollout metric.

### Round 1, async (S4, 10 steps)

`verify run --mode async --arms native,rlkernel --max-offpolicyness 1`, with both
arms in one session. Rollout overlaps training in async mode, so the step time is
bound by training, and AReaL reports no separate rollout time.

| metric | native (same session) | RL-Kernel before | RL-Kernel round 1 | round 1 / before | round 1 / native |
| --- | ---: | ---: | ---: | ---: | ---: |
| actor train (s/step) | 39.02 | 44.81 | 13.28 | 0.30x [0.28, 0.31] | 0.34x [0.34, 0.35] |
| recompute logp (s/step) | 18.27 | 24.36 | 7.16 | 0.29x [0.28, 0.31] | 0.39x [0.37, 0.42] |
| end-to-end step (s) | 63.08 | 75.04 | 26.68 | 0.36x [0.35, 0.37] | 0.42x [0.42, 0.43] |
| weight update (s/step) | 2.64 | 2.64 | 2.76 | 1.04x [1.03, 1.06] | 1.04x [1.03, 1.06] |
| startup (s) | 755 | 901 | 810 | | |
| graph capture | 7 s | 25 s | 20 s | | |

- RL-Kernel before is the baseline run's S4 arm. The baseline run's native arm
  took 61.82 s/step, within 2% of this session's 63.08 s.
- Consistency, round 1: PASS. All 129,234 same-version tokens match bitwise.
  The 499,596 mismatching tokens (of 1,269,976 compared) are all stale, generated
  under the previous weight version, and max abs diff over them is 1.74.
- The native arm in the same session has 83,318 same-version mismatches out of
  129,391 (REPORT_ONLY), which matches the baseline run's 84,056 of 129,764.

### Native sync with consistency metrics

`verify run --mode sync --arms native --native-observe` turns on the same
consistency metrics (observe mode) for the native sync arm. Async native arms
always observe. Observe mode records the metrics only; numerics and the
training path are unchanged.

| step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native tokens with train logp != rollout logp (%) | 63.9 | 63.3 | 61.1 | 65.0 | 65.8 | 62.1 | 60.7 | 61.3 | 60.4 | 61.7 |
| RL-Kernel round 1 (%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Native in total: 791,080 of 1,264,941 tokens differ (62.5%); mean abs diff is
  about 0.01 per step and the max is 1.27. RL-Kernel round 1 (S3 above): 0 of
  1,264,805, max abs diff 0.
- Overhead of the metrics, compared with the baseline run's native arm:

| metric | native | native, observe | ratio [paired 95% CI] |
| --- | ---: | ---: | ---: |
| rollout (s/step) | 10.28 | 10.18 | 0.99x [0.96, 1.02] |
| recompute logp (s/step) | 18.08 | 18.07 | 1.00x [0.99, 1.01] |
| actor train (s/step) | 38.47 | 38.56 | 1.00x [0.99, 1.02] |
| end-to-end step (s) | 72.67 | 72.55 | 1.00x [0.99, 1.01] |

</details>

## Placement

`verify run --native-rope-fusion` builds the native arm with Megatron
`apply_rope_fusion=True`. Runs with it first exposed a slowdown that biased every
earlier native number:

- **What the original runs showed.**
  - In the earlier runs, the actor shared a node with the driver, the AReaL
    controller and the Ray head. There, native actor train took 38.47 s/step (15.20
    s/step with fused RoPE). A run in another allocation, with the actor alone on
    a node, took 8.16 s/step.
  - When RL-Kernel's vLLM shared the driver's node, CUDA graph capture took 117 s,
    and the server missed the 300 s health check.
  - GEMM throughput, kernel launch latency, H2D bandwidth, TP4 all-reduce and a CPU
    loop measured the same on all four original nodes.
- **Follow-ups that did not reproduce it.**
  - An H100 follow-up on another pair of nodes (2026-11-28) put the actor on the
    driver's node. Actor train was +0.7% against the actor on the other node, and
    +1.9% with the original launch.
  - A graph-capture retest put RL-Kernel's vLLM on and off the driver's node.
    Capture took 19-20 s, cold and warm.
  - The joint re-run's actor-on/off pair gave +1.1%.
- **Ruled out from the scheduler records.**
  - Small CPU sets per Slurm step: the slow runs had the same 64 CPUs per step as
    the fast ones.
  - Other jobs on the same nodes.
  - Mixed CUDA runtimes.
- **The root cause is still open.** Both slow native runs ran in the same
  allocation, with the actor on the same node, so the effect cannot be separated
  from that allocation. These factors were not compared:
  - the date and the state of the cluster and the shared filesystem;
  - the environment bundle at the time;
  - the driver's working directory: the original script started it in the
    RL-Kernel source tree;
  - a Ray cluster that had been up for hours, for the 38.47 s run.

The layout of the joint re-run ([Measurement](#measurement)) is the recommended
one: full CPUs for every step, a fresh Ray cluster per run, the driver started
outside the source tree, no `CUDA_HOME`, the actor pinned and recorded, and an
actor-on/off pair first.

Raw runs of the original placement work and a layout map:
`areal-ropefusion-placement-run.tar.gz` in the
[release](https://github.com/fusheng-ji/RL-Kernel/releases/tag/areal-perf-round1-logs).
Follow-up runs, scheduler records and launch scripts:
[`h100-handoff/areal-placement-20261124-results/`](https://github.com/fusheng-ji/RL-Kernel/tree/77f08e747b566d21c8f6f1b011f3d2a8612064c0/h100-handoff/areal-placement-20261124-results)
(`SUMMARY.md`, `C/`, `rootcause/`; the graph-capture retest is in `rootcause/graph-capture/`).

## Tests

- The AReaL and common integration tests (`tests/integrations/orchestrators/areal`,
  `tests/integrations/common`): 187 passed, 7 skipped (GPU-only), and 1 failed.
  - The failure is `test_profiled_only_selected_versions`. It fails with torch 2.13
    ("Activity ProfilerActivity.CPU specified more than once"), on the base revision
    as well.
  - The profiler itself ran in all four profile runs on H100, with torch 2.10.
- The SM90 tests in `test_areal_strict_fastpaths_gpu.py` pass 7/7 on H100. They
  compare the new and old paths bit for bit, and skip elsewhere.
- Full CPU suite: 2,318 passed, 11 failed and 1 collection error. The 12 failures
  fail identically on the base revision and are unrelated to this change. They
  cover:
  - the ROCm aiter contract import, ROCm canonical FFN and RCCL adapter tests;
  - the cross-config CLI and runner;
  - packaged contract byte hashes;
  - the vime launcher;
  - a GRPO single-rank dispatch test;
  - a tp2/cp2 gloo logprob report.
- End to end, every RL-Kernel run of the joint re-run passes its consistency gate:
  4 sync runs, 2 async runs and the 2 profile runs.

## Raw data

All artefacts are redacted: host names, IP addresses, absolute paths, user
names, user IDs and GPU UUIDs are replaced with placeholders such as `$STORE`,
`<WORK>`, `<IP>`, `<UID>`, `<ip-N>`, `node-N` and `node-a`/`node-b`.

The [`runs/`](runs) directory holds the text artefacts in the repository:

| path | content |
| --- | --- |
| `runs/rerun/` | the joint re-run: one directory per run (`A*` actor-on/off pair, `S*` sync, `Y*` async, `P*` profiles), each with its gate result `check.json`; `COMPARE.md` and `compare.json` generated by [`rerun_tables.py`](rerun_tables.py) |
| `runs/baseline/` | the CUDA graph validation run before round 1: S2 smoke, S3 sync graph, S4 async graph, S5 sync eager |
| `runs/round1/S3-sync-graph/` | the round 1 timing and consistency run (RL-Kernel arm, 10 steps) |
| `runs/round1/S3-profile/` | profiled run, native and round 1 RL-Kernel (4 steps, actor version 3 profiled) |
| `runs/round1/S3-profile-base/` | profiled run of the RL-Kernel arm before round 1 |
| `runs/round1/S4-async-graph/` | the round 1 async run, native and RL-Kernel arms in one session (10 steps) |
| `runs/round1/S3-sync-observe/` | the native sync run with `--native-observe` (10 steps) |
| `runs/round1/COMPARE.md`, `ATTRIBUTION.md` | the earlier before/after and attribution tables (superseded timing), generated from these runs |
| `runs/round1/COMPARE-async-observe.md`, `PERF-async-observe.md` | the async and native observe tables above, with paired CIs |
| `runs/round1/STATUS.txt` | exit code, duration and arguments of every round 1 `verify run` |
| `runs/round1/probes/` | single-GPU vLLM probe results, the FA4 varlen vs grouped bitwise check, and the vLLM init cProfile |

Each stage directory holds the verifier's `REPORT.md`, `perf.json`,
`summary.json` (per-step consistency) and `spec.json`. Each arm directory holds
`run.json`, the AReaL `config.yaml`, the per-step `stats.jsonl` (all
`timeperf/*` and consistency metrics) and the vLLM `rollout.log`, which records
the graph mode and the capture time. Profiled arms also have `profile/`, with
the JSON summary and `key_averages` table for each profiled `forward_batch` and
`train_batch` call.

The joint re-run's complete logs (driver, Ray, AReaL services and the per-minute
process snapshots of both nodes) are on the
[`handoff/h100-areal-rerun-results-20261129`](https://github.com/fusheng-ji/RL-Kernel/tree/117f447930fc5b75ec5d4e5ea6f9c2dad0213603/h100-handoff/areal-rerun-20261129-results)
branch.

The complete run directories of the earlier runs are attached to the
[`areal-perf-round1-logs` release](https://github.com/fusheng-ji/RL-Kernel/releases/tag/areal-perf-round1-logs).
They include `trainer.log`, every AReaL service log (`main.log`, `merged.log`,
`actor.log`, data and proxy logs) and the readback records.

| asset | content |
| --- | --- |
| `areal-baseline-run.tar.gz` | full baseline run, S2-S6 |
| `areal-round1-run.tar.gz` | full round 1 runs: S3-sync-graph, S3-profile, S3-profile-base, and the probes |
| `areal-round1-extra-run.tar.gz` | full round 1 extra runs: S4-async-graph and S3-sync-observe |
| `areal-ropefusion-placement-run.tar.gz` | native fused-RoPE runs, pinned-actor and driver-off-node runs, launch scripts and node diagnostics; `NOTES.md` maps each directory to its layout |
| `areal-preflight-S0-S1.tar.gz` | S0 inventory and S1 preflight |
| `setup_env.log` | environment installation log |

## Caveats and next steps

- **Bitwise neutrality.** vLLM rollouts differ between runs even with identical
  code, because sampled lengths differ, and so do the training batches.
  End-to-end runs therefore cannot prove that a change is bitwise neutral.
  - Each change is proven by the GPU path-equivalence tests.
  - Each run must show 0 mismatches between training and rollout.
- **Scope.** The fast paths cover CP=1. CP>1 keeps the grouped attention path
  unchanged.
- **One allocation.** All timing comes from one allocation on one node pair.
  Repeats agree within 1%. The cause of the earlier slowdown is open
  ([Placement](#placement)).
- **Round 2 targets**, ordered by the joint re-run:
  - **Rollout.** The RL-Kernel rollout takes 1.16x to 1.18x the time of native,
    and it bounds the async step. The per-forward host overhead
    ([vLLM graph capture](#vllm-graph-capture-25-s-vs-7-s)) is the candidate:
    GEMM heuristic lookups, FA4 Python dispatch and the RL-Kernel wrappers.
  - **Deterministic TP all-reduce.** It takes 2.16 s of GPU time per profiled
    train call, and fused native has no counterpart. Making it cheaper while
    keeping it deterministic is part of the consistency contract.
  - **Smaller items:**
    - cache GEMM heuristics or pin the algorithm;
    - call the compiled FA4 kernels without the Python dispatch layer;
    - fuse the RL-Kernel wrappers to cut custom-op dispatch;
    - reduce the framework's host syncs (`_local_scalar_dense`: about 6.2k calls
      per profiled step in native and 5.5k in RL-Kernel, counted in the earlier
      profiles).
