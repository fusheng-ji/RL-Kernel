# RFC #872 task 23 (heterogeneous TP) on H100: results

Scripts: `h100-handoff/rfc872-t23-hetero-tp-20261208/`. Allocation 1 ran the tree at `e6f5f1aa3`, allocation 2 (the
re-queue of 2026-12-09) at `6acf55733`; both are code `9e06492bc`, and both builds give the same `_C` (sha256
`dd86f8c986e10a1c...`). Times are UTC.

## Allocation

Two allocations, each 2 nodes x 4 H100 94 GB (node-a, node-b; different machines in the two allocations), NumCPUs 184
(92 per task), exclusive while T23 ran; actor node = head (node-a).

| allocation | tree | runs | start | end |
|---|---|---|---|---|
| 1 | `e6f5f1aa3` | A0, A1, A2 (first attempt, in `not-green/`) | 2026-12-09T01:08Z (build 01:11Z) | 2026-12-09T03:38Z |
| 2 | `6acf55733` | A2 to C4 (A0 and A1 skipped as trusted, kept) | 2026-12-09T13:42Z (build 13:43Z) | 2026-12-09T15:40Z |

## Step 0

- Fresh clone of `handoff/h100-rfc872-t23-hetero-tp-20261208` on the shared filesystem; for the re-queue
  `git pull --ff-only` to `6acf55733`, clean.
- Bundle `PYTHONPATH` check (2026-11-29 step 0.3): as before, nothing found.
- `grep -n "CANONICAL" "$AREAL_BUNDLE/activate.sh" "$RR_BUNDLE_SCRIPTS/cluster_env.sh"`: printed nothing (both allocations).

## build/build-check.txt (allocation 2)

```
tree: 6acf55733 (code = 9e06492bc)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 11
t23 6acf55733 _C rl_engine/_C.cpython-312-x86_64-linux-gnu.so sha256 dd86f8c986e10a1c round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True
BUILD OK
```

Allocation 1's check is `build/build-check-e6f5f1aa3.txt` (same lines, tree `e6f5f1aa3`).

## rr_table.py

`python3 rr_table.py "$RR_OUT/runs"`, unchanged:

| run | verdict | expect | expectation | mode | train TP/CP | rollout TP x DP | canonical TP / vocab | consistency | compared | mismatching | same-version | same-version mismatching | mixed-seq same-version | mixed mismatching | max abs diff | train_step s | startup s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0-ref-t4r4-noC | TRUSTED | clean | met | sync | 4/1 | 4 x 1 | unset | PASS | 388174 | 0 | 388174 | 0 | 0 | 0 | 0 | 7.16 | 599 |
| A1-neg-t4r2-noC | TRUSTED | diverge | met | sync | 4/1 | 2 x 2 | unset | FAIL | 387130 | 181075 | 387130 | 181075 | 0 | 0 | 0.907 | 7.13 | 472 |
| A2-fix-t4r2-C4 | TRUSTED | clean | met | sync | 4/1 | 2 x 2 | 4 / 151936 | PASS | 386594 | 0 | 386594 | 0 | 0 | 0 | 0 | 7.13 | 548 |
| A3-fix-t4r2-C8 | TRUSTED | clean | met | sync | 4/1 | 2 x 2 | 8 / 151936 | PASS | 389523 | 0 | 389523 | 0 | 0 | 0 | 0 | 7.77 | 535 |
| B1-fix-t4r1-C4 | TRUSTED | clean | met | sync | 4/1 | 1 x 4 | 4 / 151936 | PASS | 387219 | 0 | 387219 | 0 | 0 | 0 | 0 | 7.24 | 523 |
| B2-neg-t4r1-noC | TRUSTED | diverge | met | sync | 4/1 | 1 x 4 | unset | FAIL | 388280 | 184193 | 388280 | 184193 | 0 | 0 | 0.737 | 7.21 | 518 |
| B3-ref-t4r4-C4 | TRUSTED | clean | met | sync | 4/1 | 4 x 1 | 4 / 151936 | PASS | 388083 | 0 | 388083 | 0 | 0 | 0 | 0 | 7.15 | 470 |
| B4-async-t4r2-C4 | TRUSTED | clean | met | async | 4/1 | 2 x 2 | 4 / 151936 | PASS | 1277919 | 472804 | 199999 | 0 | 70571 | 0 | 1.81 | 7.08 | 483 |
| C1-rev-t2r4-C4 | NOT_TRUSTED | record | recorded | sync | 2/1 | 4 x 1 | 4 / 151936 | FAIL |  |  |  |  |  |  |  |  |  |
| C2-cp-t2c2r4-C4 | NOT_TRUSTED | record | recorded | sync | 2/2 | 4 x 1 | 4 / 151936 | FAIL |  |  |  |  |  |  |  |  |  |
| C3-mixed-t4r4-async | TRUSTED | record | recorded | async | 4/1 | 4 x 1 | unset | PASS | 529849 | 190321 | 96382 | 0 | 49543 | 0 | 1.01 | 2.84 | 462 |
| C4-pad-t4r2-C4P-small | TRUSTED | record | recorded | sync | 4/1 | 2 x 2 | 4 / 152064 | PASS | 12288 | 0 | 12288 | 0 | 0 | 0 | 0 | 0.509 | 462 |

Problems (health gates):

- C1-rev-t2r4-C4: trainer returncode 1
- C1-rev-t2r4-C4: stats.jsonl has 0 rows, expected 3
- C2-cp-t2c2r4-C4: trainer returncode 1
- C2-cp-t2c2r4-C4: stats.jsonl has 0 rows, expected 3

Trainer error lines (last 10 per failed run):

- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m [31m[1;38;2;180;140;80m(AReaL)[0m [31m20261209-16:05:23.885 EngineBP ERROR: Engine method 'ppo_update' failed: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 126.00 MiB. GPU 0 has a total capacity of 93.09 GiB of which 68.69 MiB is free. Including non-PyTorch memory, this process has 93.01 GiB memory in use. Of the allocated memory 90.34 GiB is a`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m     raise RuntimeError(`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m RuntimeError: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m [31m[1;38;2;180;140;80m(AReaL)[0m [31m20261209-16:05:23.885 EngineBP ERROR: Engine method 'ppo_update' failed: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 126.00 MiB. GPU 0 has a total capacity of 93.09 GiB of which 70.69 MiB is free. Including non-PyTorch memory, this process has 93.01 GiB memory in use. Of the allocated memory 90.34 GiB is a`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m     raise RuntimeError(`
- C1-rev-t2r4-C4: `[36m(RayWorkerProcessLauncher pid=1886119)[0m RuntimeError: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C1-rev-t2r4-C4: `[rank0]:     raise EngineCallError(`
- C1-rev-t2r4-C4: `[rank0]: areal.infra.scheduler.exceptions.EngineCallError: Failed to call method 'ppo_update' on worker 'actor/0': Unexpected error: Failed to call method 'ppo_update' on worker 'actor/0': Engine method 'ppo_update' failed: Error occurred in packed context parallel forward pass on model DistributedD`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m [31m[1;38;2;180;140;80m(AReaL)[0m [31m20261209-16:16:22.591 EngineBP ERROR: Engine method 'ppo_update' failed: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 MiB. GPU 0 has a total capacity of 93.09 GiB of which 10.69 MiB is free. Including non-PyTorch memory, this process has 93.07 GiB memory in use. Of the allocated memory 89.54 GiB is al`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m     raise RuntimeError(`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m RuntimeError: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m [31m[1;38;2;180;140;80m(AReaL)[0m [31m20261209-16:16:22.592 EngineBP ERROR: Engine method 'ppo_update' failed: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 MiB. GPU 0 has a total capacity of 93.09 GiB of which 10.62 MiB is free. Including non-PyTorch memory, this process has 93.07 GiB memory in use. Of the allocated memory 89.54 GiB is al`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m     raise RuntimeError(`
- C2-cp-t2c2r4-C4: `[36m(RayWorkerProcessLauncher pid=1914108)[0m RuntimeError: Error occurred in packed context parallel forward pass on model DistributedDataParallel(`
- C2-cp-t2c2r4-C4: `[rank0]:     raise EngineCallError(`
- C2-cp-t2c2r4-C4: `[rank0]: areal.infra.scheduler.exceptions.EngineCallError: Failed to call method 'ppo_update' on worker 'actor/2': Unexpected error: Failed to call method 'ppo_update' on worker 'actor/2': Engine method 'ppo_update' failed: Error occurred in packed context parallel forward pass on model DistributedD`

## Notes and deviations

- **First A2 (allocation 1)**: out of memory in `ppo_update` at step 2 on all 4 actor ranks (canonical vocab 152064,
  full-vocab logp redistribution), then no output until the 2 h cap (`STOP.txt`: "stopped: over 7200 s"). Moved to
  `not-green/A2-fix-t4r2-C4/` as the re-queue section says, with `REASON.txt`; its logs are included there. Tiers B and C
  did not run in allocation 1.
- **C1-rev-t2r4-C4 and C2-cp-t2c2r4-C4** (expect "record") ran out of GPU memory in `ppo_update` (packed context
  parallel forward): C1 tried to allocate 126 MiB with 68.69 MiB free, C2 32 MiB with 10.69 MiB free (GPU 0, 93.09 GiB).
  `rr_run.sh` stopped each 120 s after the OOM line; 0 stats rows, NOT_TRUSTED, the queue went on as designed.
- `rr_queue.sh`'s output (not part of the results) has 72 lines
  `rr_run.sh: line 80: <WORK>/runs/<id>/run/rlkernel/stats.jsonl: No such file or directory` (7 to 8 per run, A2 to C4,
  while a run waited for its first stats row); they do not affect the results.
- Order: C4-pad ran before C3-mixed (the queue's order in `6acf55733`).
