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
   C4 = 4 / 152064 (one value >= both TPs, task 23's proposal). C8 = 8 / 152576 (the VIME 8xH100
   matrix value).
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
| A | A2-fix-t4r2-C4 | 4/1 | 2 x 2 | C4 | sync, 3 | clean | stop |
| A | A3-fix-t4r2-C8 | 4/1 | 2 x 2 | C8 | sync, 3 | clean | stop |
| B | B1-fix-t4r1-C4 | 4/1 | 1 x 4 | C4 | sync, 3 | clean | stop |
| B | B2-neg-t4r1-noC | 4/1 | 1 x 4 | unset | sync, 3 | diverge | go on |
| B | B3-ref-t4r4-C4 | 4/1 | 4 x 1 | C4 | sync, 3 | clean | stop |
| B | B4-async-t4r2-C4 | 4/1 | 2 x 2 | C4 | async, 10, offpolicyness 1 | clean | stop |
| C | C1-rev-t2r4-C4 | 2/1 | 4 x 1 | C4 | sync, 3 | record (may OOM: 8B with Adam on 2 GPUs) | go on |
| C | C2-cp-t2c2r4-C4 | 2/2 | 4 x 1 | C4 | sync, 3 | record | go on |
| C | C3-mixed-t4r4-async | 4/1 | 4 x 1 | unset | async, 10, offpolicyness 2, `max_new_tokens` 2048, batch 8 | record | go on |

- **Time:** build about 15 min, tier A about 60 min, B about 70 min, C about 70 min. **All tiers: about
  3.6 h on one 2 x 4 H100 allocation.** With less time, run A, then B, then C. `rr_queue.sh` checks the
  remaining time before each run and stops cleanly if the next run does not fit.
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

The **expectation** (clean / diverge / record) is compared and reported, not gated:

- **clean:** verdict PASS with 0 mismatching tokens (sync) or 0 same-version mismatching tokens (async).
- **diverge:** the trainer exited 0 and mismatching tokens > 0, which means a silent divergence.
- **record:** reported only.

An unmet expectation is the finding of the run, so the queue goes on. The queue stops only when a run
marked `stop` is not TRUSTED. If a "diverge" run fails instead, keep its trainer error: `check.json`
lists the error lines, and "the run refuses" is a result too.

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
- **C3 may report 0 mixed-sequence same-version tokens**, as round 1 did. That number is the result.
  Do not tune the run to change it.
