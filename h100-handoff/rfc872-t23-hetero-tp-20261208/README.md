# RFC #872 task 23 on H100: heterogeneous-TP probe (training TP != rollout TP)

Task 23 of RL-Align/RL-Kernel#872 covers heterogeneous TP, CP > 1 and mixed-version continuation.
This directory is evidence only. It changes no RL-Kernel code and does not depend on the task 4 / task 8
PRs. It runs the round-1 AReaL launcher (`verify run`) in the layout of the 2026-11-29 joint re-run
and asks three questions on real hardware:

1. **Silent divergence.** Train TP4 with rollout TP2 (or TP1) in strict mode, with
   `RL_KERNEL_STRICT_CANONICAL_TP` unset. Each side defaults the canonical TP to its own physical TP, so
   the two reduce in different trees. Expected: the run completes with no error and reports mismatching
   tokens.
2. **The fix.** The same layouts with one canonical TP and canonical vocab exported to both sides
   (`verify run --env`, which reaches the actor and the vLLM servers). Expected: 0 mismatching tokens.
   C4 = TP 4 (one value >= both TPs, task 23's proposal), C8 = TP 8 (the VIME 8xH100 matrix value),
   both with canonical vocab 151936 = the physical vocab of both sides (see "Re-queue 2026-12-09").
3. **Exploratory (recorded, not gated).** Reversed TP (train TP2 / rollout TP4), training CP2, and an
   async run built to produce mixed-version trajectories.

## Branches

| branch | content |
|---|---|
| `handoff/h100-rfc872-t23-hetero-tp-20261208` (this one) | round 1 `75d229a58` (code `9e06492bc`, the tree of the 2026-11-29 re-run) plus this directory |
| `handoff/h100-rfc872-t23-hetero-tp-results-20261208` | expected back: results, created from the tip of this branch, fast-forward only |

One tree, one `_C` build (`rr_build.sh`).

## Runs

Every run: Qwen3-8B / gsm8k, `--scheduler ray --nodes 2 --gpus 4 --vllm-execution graph`, RL-Kernel arm
only, spec defaults otherwise (batch 32 x 4 samples, `max_new_tokens` 1024). Actor on node-a, vLLM on
node-b. One fresh Ray cluster per run. "rollout 2 x 2" = two vLLM servers of TP2 (`vllm:d2p1t2`).

| tier | id | train TP/CP | rollout TP x DP | canonical | mode, steps | expect | queue on failure |
|---|---|---|---|---|---|---|---|
| A | A0-ref-t4r4-noC | 4/1 | 4 x 1 | unset | sync, 3 | clean | stop |
| A | A1-neg-t4r2-noC | 4/1 | 2 x 2 | unset | sync, 3 | diverge | go on |
| A | A2-fix-t4r2-C4 | 4/1 | 2 x 2 | C4 | sync, 3 | clean | go on |
| A | A3-fix-t4r2-C8 | 4/1 | 2 x 2 | C8 | sync, 3 | clean | go on |
| B | B1-fix-t4r1-C4 | 4/1 | 1 x 4 | C4 | sync, 3 | clean | go on |
| B | B2-neg-t4r1-noC | 4/1 | 1 x 4 | unset | sync, 3 | diverge | go on |
| B | B3-ref-t4r4-C4 | 4/1 | 4 x 1 | C4 | sync, 3 | clean | go on |
| B | B4-async-t4r2-C4 | 4/1 | 2 x 2 | C4 | async, 10, offpolicyness 1 | clean | go on |
| C | C1-rev-t2r4-C4 | 2/1 | 4 x 1 | C4 | sync, 3 | record (may OOM: 8B with Adam on 2 GPUs) | go on |
| C | C2-cp-t2c2r4-C4 | 2/2 | 4 x 1 | C4 | sync, 3 | record | go on |
| C | C4-pad-t4r2-C4P-small | 4/1 | 2 x 2 | TP 4, vocab 152064 | sync, 3, batch 4 x 2 samples, `max_new_tokens` 512 | record | go on |
| C | C3-mixed-t4r4-async | 4/1 | 4 x 1 | unset | async, 10, offpolicyness 2, `max_new_tokens` 2048, batch 8 | record | go on |

- **Time:** build about 15 min, tier A about 60 min, B about 70 min, C about 85 min. **All tiers: about
  3.9 h on one 2 x 4 H100 allocation** (the 2026-12-09 re-queue: about 3.4 h, A0 and A1 are done).
  With less time, run A, then B, then C. `rr_queue.sh` checks the remaining time before each run and
  stops cleanly if the next run does not fit.
- The configs of all 11 runs were generated with `verify run --dry-run` before this handoff (CPU, no GPU).
  The canonical variables land in both the rollout and the actor sections of each AReaL config.

## Gates (`rr_check.py`)

**TRUSTED** (the run itself is usable) means everything the task-22 runbook gates, adapted:

- trainer exit 0 and one `stats.jsonl` row per step;
- 8 GPUs and this tree on both nodes and in the driver;
- the actor on node-a (at least train TP x CP ranks) and vLLM on node-b;
- every snapshotted process imports this tree;
- **the canonical layout reached both sides exactly as asked.** The snapshots record
  `RL_KERNEL_STRICT_CANONICAL_TP` and `_VOCAB_SIZE` from `/proc/<pid>/environ` of the actor and vLLM
  processes. A C4/C8 run must show the asked values on both nodes. A "noC" run must show them on
  neither, and the Ray base environment (probe) must not carry them.

The **expectation** (clean / mixed / diverge / record) is compared and reported, not gated:

- **clean:** verdict PASS with 0 mismatching tokens (sync) or 0 same-version mismatching tokens (async).
- **mixed:** clean, and the async run has same-version tokens inside mixed-version sequences (> 0,
  none mismatching). Used by tier M.
- **diverge:** the trainer exited 0 and mismatching tokens > 0, which means a silent divergence.
- **record:** reported only.

An unmet expectation is the finding of the run, so the queue goes on. The queue stops when the
reference A0 is not TRUSTED, or after 3 runs in a row that are not TRUSTED. If a "diverge" run fails
instead, keep its trainer error: `check.json` lists the error lines, and "the run refuses" is a result
too.

`rr_run.sh` stops a run early, writes the reason to `STOP.txt` and still runs `rr_check.py` (the reason
becomes a problem in `check.json`) when:
- a run log shows a CUDA OOM and the trainer is still alive 120 s later (`fatal-lines.txt` keeps the
  lines);
- no new `stats.jsonl` row arrives for 25 min (`RR_STALL_S`, default 1500) after the first one;
- there is no first row after 60 min, or the run is longer than twice its estimate plus 10 min.

## Re-queue 2026-12-09 (after the A2 OOM)

The first allocation (2026-12-08/09) gave A0 TRUSTED and A1 as designed. A2 ran out of memory in
`ppo_update` at step 2 on all 4 actor ranks (4.64 GiB requested, 91.39 GiB in use) and then printed
nothing until the 2 h cap. Tiers B and C did not run.

- **Cause of the OOM.** This launcher pads neither side: the Megatron LM head and vLLM both hold the
  Qwen3-8B vocab 151936 (`RL_KERNEL_VLLM_PADDED_VOCAB_SIZE=151936`; `head.py` checks local x TP against
  it). A2 asked for canonical vocab 152064 (VIME's padding to 128 x C). Whenever the canonical vocab
  differs from the physical one, `_strict_logp_vocab_summaries` all-gathers the full-vocab logits of the
  whole micro-batch, copies them for the permute, pads them and slices a canonical shard. At the default
  16384-token micro-batch each full-vocab BF16 copy is 16384 x 152064 x 2 B = 4.64 GiB, the size of the
  failed allocation. Step 1 most likely fits because the Adam state is only allocated at the first
  optimizer step; at step 2 it is resident.
- **Cause of the silence.** AReaL's Ray scheduler re-sends a failed engine call (its `except Exception`
  also catches the HTTP 500 error it raises itself), so the actors re-enter `ppo_update` after the OOM
  and most likely block in a collective, with nothing logged (the trainer logs would confirm it).
- **What changed (scripts only, same RL-Kernel code and build).**
  - C4 and C8 use canonical vocab 151936, which divides by 4 and 8. No logp redistribution is needed.
  - The padded layout (C4 with vocab 152064) stays as one recorded run, C4-pad-t4r2-C4P-small, with a
    small batch so that its full-vocab copies fit.
  - Only A0 stops the queue; every other run goes on, up to 3 not-TRUSTED runs in a row.
  - Per-run caps and fail-fast stops (above); GPU memory in the snapshots.

Steps for the re-queue:
1. `git -C "$RR_TREE" pull --ff-only`, then `bash rr_build.sh <JOB>` (re-tags the tree with the new
   head; `BUILD OK` as before).
2. Move the failed run aside:
   `mkdir -p "$RR_OUT/not-green" && mv "$RR_OUT/runs/A2-fix-t4r2-C4" "$RR_OUT/not-green/"`, and write
   `"$RR_OUT/not-green/A2-fix-t4r2-C4/REASON.txt"`: "OOM in ppo_update step 2 with canonical vocab 152064
   (full-vocab logp redistribution); retry hang until the 2 h cap".
3. `bash rr_queue.sh <JOB>`. A0 and A1 are skipped (trusted, kept); A2 onward runs.
4. If time is short, `bash rr_queue.sh <JOB> B C` skips A2 and A3 and still runs tiers B and C.

Return the results as in step 3, on the same results branch, with `not-green/A2-fix-t4r2-C4/` included.

## Round 3 (tier S): train TP2 with a smaller micro-batch

In round 2, C1 (train TP2 / rollout TP4) and C2 (train TP2 + CP2 / rollout TP4) ran out of memory in
the first `ppo_update` at the default 16k-token micro-batch, so they said nothing about bitwise
equality. `verify run` has no micro-batch option, but a smaller batch makes one small micro-batch per
step, as in C4-pad.

- **Sizes.** SMALL = batch 4 x 2 samples x 512 new tokens, about 5k tokens per micro-batch. TINY =
  batch 2 x 2 x 512, about 2.5k.
- **Budget.**
  - Round 2 measured step-1 reserved memory at TP4: 72.85 GiB at 16k tokens and 34.9 GiB at SMALL, over
    about 20 GiB of weights, gradients and master copy.
  - At train TP2 these fixed parts double, to about 39 GiB. The Adam state, which is allocated at the
    first optimizer step, adds about 30.5 GiB.
  - Activations are about 1.4-1.5x those of TP4 per token.
  - So step 2 of C1 is about 95 GiB at SMALL (does not fit a 93 GiB GPU) and about 82 GiB at TINY.
  - C2 shards the optimizer over CP, so it should fit at SMALL. Its TINY run is the fallback.
- **Runs** (all `go`; the queue goes on when one fails):

  | id | train TP/CP | rollout TP | canonical | size | expect |
  |---|---|---|---|---|---|
  | S1-rev-t2r4-C4-tiny | 2/1 | 4 | 4 / 151936 | TINY | clean |
  | S2-cp-t2c2r4-C4-small | 2/2 | 4 | 4 / 151936 | SMALL | clean |
  | S3-ref-t4r1-C4-small | 4/1 | 1 x 4 | 4 / 151936 | SMALL | clean (same-size reference, B1 layout) |
  | S4-rev-t2r4-noC-tiny | 2/1 | 4 | unset | TINY | diverge (control for S1) |
  | S5-cp-t2c2r4-noC-small | 2/2 | 4 | unset | SMALL | diverge (control for S2) |
  | S6-ref-t4r1-C4-tiny | 4/1 | 1 x 4 | 4 / 151936 | TINY | clean (same-size reference) |
  | S7-cp-t2c2r4-C4-tiny | 2/2 | 4 | 4 / 151936 | TINY | clean (C2 fallback size) |
  | S8-rev-t2r4-C4-small | 2/1 | 4 | 4 / 151936 | SMALL | record (C1 memory boundary) |

- **Memory.** `check.json` now has a `memory` block, and the table has two new columns:
  - the step-1 reserved memory from AReaL's "before first gradient synchronization" line;
  - the largest "in use" figure of any CUDA OOM message.

  Each control runs at the same size as its canonical run, so the two show what the canonical
  chunking on the TP2 side costs.
- **Time.** About 11 min per run, mostly startup: about 1.5 h for the 8 runs, plus the build.

Steps:
1. Use a new output root (`RR_OUT`), clone this branch at its tip into `$RR_OUT/trees/rlk-t23`, then
   `bash rr_build.sh <JOB>` (`BUILD OK`).
2. `bash rr_queue.sh <JOB> S`.
3. Return the results as in step 3 below, on a new branch
   `handoff/h100-rfc872-t23-hetero-tp-results-r3-20261210`, created from the tip of this branch, in
   `h100-handoff/rfc872-t23-hetero-tp-20261208-results-r3/`.

## Round 4 (tier M): mixed-version continuation on the train-TP2 layouts

Round 3 (tier S) matched bitwise on train TP2 / rollout TP4 and train TP2 + CP2 / rollout TP4 with
canonical 4 / 151936, but in sync mode, so no sequence crossed a weight update. Mixed-version
continuation was covered only on train TP4 / rollout TP2 (B4). Tier M runs the two new layouts in async
mode and adds canonical TP 8 on both.

- **Size.** ASYNC_S = batch 2 x 2 samples x 1024 new tokens, about 4.7k tokens per micro-batch, below
  SMALL (S8: train TP2 at SMALL ran with 58.8 GiB reserved at step 1). Async, 10 steps, off-policyness
  1, `--min-same-version-tokens 1000` (10 steps give about 41k compared tokens; the default floor is
  10k).
- **New expectation `mixed`** (`rr_check.py`): clean (verdict PASS, 0 same-version mismatches), and
  the run has same-version tokens inside mixed-version sequences (> 0, none mismatching). If a run is
  clean but has no mixed tokens, the expectation is "NOT MET": a coverage gap, not a failure.
- **Runs** (all `go`, in priority order; 2 nodes x 4 GPUs, as in round 3):

  | id | train TP/CP | rollout TP | canonical | mode, size | expect |
  |---|---|---|---|---|---|
  | M1-async-rev-t2r4-C4 | 2/1 | 4 | 4 / 151936 | async 10, ASYNC_S | mixed |
  | M2-async-cp-t2c2r4-C4 | 2/2 | 4 | 4 / 151936 | async 10, ASYNC_S | mixed |
  | M3-async-rev-t2r4-noC | 2/1 | 4 | unset | async 10, ASYNC_S | diverge (control for M1) |
  | M4-async-cp-t2c2r4-noC | 2/2 | 4 | unset | async 10, ASYNC_S | diverge (control for M2) |
  | M5-c8-rev-t2r4-C8-tiny | 2/1 | 4 | 8 / 151936 | sync 3, TINY | clean |
  | M6-c8-cp-t2c2r4-C8-tiny | 2/2 | 4 | 8 / 151936 | sync 3, TINY | clean |

- **Time.** About 13 min per async run and 11 min per sync run, mostly startup: about 1.3 h for the 6
  runs, plus the build (about 2.5 min fresh).

Steps:
1. Use a new output root (`RR_OUT`), clone this branch at its tip into `$RR_OUT/trees/rlk-t23`, then
   `bash rr_build.sh <JOB>` (`BUILD OK`). The `_C` sha256 is not compared with earlier rounds: a fresh
   build embeds the tree's paths. Record it in SUMMARY, and check that both nodes map the same `_C`.
2. `bash rr_queue.sh <JOB> M`.
3. Return the results as in step 3 below, on a new branch
   `handoff/h100-rfc872-t23-hetero-tp-results-r4-20261210`, created from the tip of this branch, in
   `h100-handoff/rfc872-t23-hetero-tp-20261208-results-r4/`.

**Re-run of M1/M2 (2026-12-10).** At `b3facba7b`, `rr_run.sh` rejected the new expectation `mixed`
("bad EXPECT", exit 2) before it created a run directory, so M1 and M2 did not run. M3 to M6 ran. This
commit adds `mixed` to `rr_run.sh`; nothing else changes. Re-run in the same allocation layout and the
same `RR_OUT`:
1. `cp "$RR_OUT/build/build-check.txt" "$RR_OUT/build/build-check-b3facba7b.txt"` (the build rewrites it).
2. `git -C "$RR_TREE" pull --ff-only`, then `bash rr_build.sh <JOB>` (`BUILD OK`). The code is
   unchanged, so ninja has no work and `_C` keeps its sha256. Check that.
3. `bash rr_queue.sh <JOB> M`. M3 to M6 are skipped as TRUSTED, and only M1 and M2 run, about 30 min.
4. Return all six runs together on the r4 results branch, and record both tree ids in SUMMARY.

## Step 0: prepare (login node, no GPU)

1. Check out this branch on the shared filesystem (a fresh clone, never a tree installed with
   `pip install -e`):
   ```bash
   git clone -b handoff/h100-rfc872-t23-hetero-tp-20261208 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-t23"
   ```
   Run the scripts from `$RR_OUT/trees/rlk-t23/h100-handoff/rfc872-t23-hetero-tp-20261208/`.
2. Set, and keep for the whole allocation:
   - `AREAL_BUNDLE` and `RR_BUNDLE_SCRIPTS`: the same bundle as the 2026-11-29 re-run and task 22;
   - `RR_OUT`: a new output root on the shared filesystem, not under the home quota.

   `RR_TREE` defaults to `$RR_OUT/trees/rlk-t23`.
3. Repeat the bundle's `PYTHONPATH` check from the 2026-11-29 re-run (its step 0.3). Also check that
   neither `activate.sh` nor `cluster_env.sh` exports `RL_KERNEL_STRICT_CANONICAL_*`:
   ```bash
   grep -n "CANONICAL" "$AREAL_BUNDLE/activate.sh" "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
   ```
   It must print nothing. If it prints a line, stop and report.

## Step 1: build (in the allocation)

```bash
bash rr_build.sh <JOB>     # $RR_OUT/build/build-check.txt must end with BUILD OK
```

`build-check.txt` must show `round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True`, with
`_C` loaded from inside the tree. If not, stop and report.

## Step 2: run

```bash
bash rr_queue.sh <JOB>             # tiers A B C
bash rr_queue.sh <JOB> A           # tier A only, if time is short
```

Same rules as the 2026-11-29 re-run and task 22:
- Start from a plain login shell in tmux, with no `SLURM_*` step variables.
- Run one run at a time. Each run cancels only its own `rr_*` steps.
- No `ray stop` or `pkill`, and never touch other users' processes.
- Tell the coordinator when the queue starts and when it ends or stops.

## Step 3: return the results

Create `handoff/h100-rfc872-t23-hetero-tp-results-20261208` from the tip of this branch. Add
`h100-handoff/rfc872-t23-hetero-tp-20261208-results/` containing:

- `SUMMARY.md`. Data only:
  - the allocation: nodes as node-a/node-b, NumCPUs, start and end in UTC;
  - the step 0 findings;
  - `build/build-check.txt`;
  - the output of `python3 rr_table.py "$RR_OUT/runs"`, pasted unchanged;
  - deviations, if any.
- `build/` and `rr.log`.
- `runs/<id>/` per run, as for task 22:
  - everything `rr_run.sh` wrote outside `run/`;
  - from `run/`: `REPORT.md`, `perf.json`, `summary.json`, `spec.json`, `driver-import.txt`;
  - `rlkernel/{run.json, stats.jsonl, config.yaml, trainer.log, rollout.log}`;
  - `rlkernel/fileroot/**/*.log`.

  Leave out `rollout/*.jsonl`, `readback/`, `name_resolve/` and `*.lock`.
- `not-green/<id>/` for runs moved aside before a re-queue, each with a one-line reason.

Before pushing, **redact as for the 2026-11-29 and task-22 results**:
- Replace the user, group, paths, job ids, node names, IPs, GPU UUIDs and host hashes with the same
  placeholders: `<USER>`, `<WORK>`, `<JOB_1>`, `node-a`/`node-b`, `<IP>`, `<GPU-UUID>`.
- Rename the user directory under `fileroot/logs/` to `user`.
- Redact `check.json`, which lists log paths.
- A segment of a path rule stops at `:` `;` `,` `=`.

Commit with `git commit -s`, without AI attribution. Push fast-forward only, never force.

## Known pitfalls

All of the 2026-11-29 list applies:
- `verify run` exits 0 on a failed run;
- exported `CUDA_HOME`;
- stale Ray clusters;
- worker import time;
- `/tmp` cleared between jobs.

In addition:

- **"diverge" runs end with verdict FAIL.** `verify run` then exits non-zero, which is expected. Only
  `check.json` decides.
- **C1 (train TP2) may run out of memory.** Megatron `d1` holds the full Adam state on 2 GPUs. Record
  the error; the queue goes on.
- **After a CUDA OOM, AReaL re-sends the engine call** and the run can hang with no output.
  `rr_run.sh` stops it 120 s after the OOM line appears.
- **C3 may report 0 mixed-sequence same-version tokens**, as round 1 did. That number is the result.
  Do not tune the run to change it.
