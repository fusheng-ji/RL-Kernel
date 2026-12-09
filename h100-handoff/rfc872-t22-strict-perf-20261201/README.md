# RFC #872 task 22 on H100: strict-path A/B (before vs after) against fused native

Task 22 of RL-Align/RL-Kernel#872 reduces the cost of the strict (bitwise-consistent) arm. This
directory measures it in the layout of the 2026-11-29 joint re-run (results:
`handoff/h100-areal-rerun-results-20261129`), so its numbers line up with that table.

What changed between the two trees (both carry round 1, hihaluemen/RL-Kernel#1):

- **Two-shot deterministic all-reduce** (`csrc/cuda/collectives/deterministic_collective.cu`):
  fused all-reduces of at least 8 MiB on TP >= 4 reduce one 16-byte-aligned slice per rank with
  the same fixed tree, then gather the slices. Bitwise identical to the one-shot schedule; half
  the remote reads at TP4. Used by Megatron's strict TP reduce (128 MB messages here) and by vLLM
  prefill batches of 1024 tokens or more; decode stays on the one-shot schedule. Tier 0 sweeps the
  threshold on H100 (B200 breaks even at 8 MiB).
- **Eager custom-op fast path** (`rl_engine/utils/eager_dispatch.py`): eager no-grad calls of the
  strict RMSNorm, all-reduce, packed FFN and SM90 GEMM ops call the op's body directly instead of
  going through `torch.library` dispatch. Same code, same tensors; compiled callers still get the
  op.

Everything here is measurement. Nothing in this directory changes RL-Kernel code.

## Branches

| branch | content |
|---|---|
| `handoff/h100-rfc872-t22-strict-perf-20261201` (this one) | "after": round 1 (`75d229a58`, code `9e06492bc`) merged with `perf/areal-strict-path` (task 22), plus this directory |
| `handoff/h100-areal-rerun-20261129` @ `75d229a58` | "before": round 1, exactly the tree of the 2026-11-29 re-run's S3/Y2/P3 |
| `handoff/h100-rfc872-t22-strict-perf-results-20261201` | expected back: results, created from the tip of this branch, fast-forward only |

`csrc/` differs between the trees, so each tree gets its own `_C` build (`rr_build.sh`).

## Arms and runs

| arm | tree | how |
|---|---|---|
| strict before | before | `--arms rlkernel` |
| strict after | after | `--arms rlkernel` |
| native, fused RoPE | after (native code is unchanged by task 22) | `--arms native --native-rope-fusion`; sync adds `--native-observe` |

Every run: Qwen3-8B / gsm8k, `--scheduler ray --nodes 2 --gpus 4 --vllm-execution graph`, spec
defaults (batch 32 x 4 samples, vLLM TP4, Megatron TP4). One arm and a fresh Ray cluster per run.

| tier | runs | what for | est. min |
|---|---|---|---:|
| 0 | `rr_gpu_checks.sh` on node-a, after tree | two-shot vs one-shot bitwise test (TP 2/4), fast-path test, all-reduce microbenchmark TP 2/4. **Gate: both tests pass, every benchmark row bitwise=True** | 15 |
| B | SB before, SA after, SN native fused: sync, 10 steps | main sync table | 56 |
| D | YA after, YB before, YN native fused: async, 10 steps, `--max-offpolicyness 1` | main async table (reverse order) | 54 |
| C | PA after, PB before: sync, 4 steps, `--profile-steps 3` | the det all-reduce range before/after in one allocation | 70 |
| E (optional) | SA2, SB2: repeats | run-to-run spread of the strict A/B | 40 |
| R (round 2) | YB2 before, YA2 after: async repeats, before first | run-to-run spread of the async A/B (round 1's YA had one 30 s AReaL callback timeout) | 40 |

- Builds at the start: two `_C` builds, 1-2 min each with `ninja` on PATH, about 15 min each without.
- **0 + B + D + C: about 3.6 h with the builds. With E: about 4.3 h.** Ask for one 2 x 4 H100
  allocation of **5 h**, held by this account only. With only 3 h, run 0, B and D.
- `rr_queue.sh` checks the remaining time before each run and stops cleanly if the next run does not fit.

## Layout

Unchanged from the 2026-11-29 re-run (its README, "Layout"): fresh Ray per run with the head on
node-a and the worker on node-b, both with the run's tree first on `PYTHONPATH`; every step a
top-level `srun --overlap --ntasks=1 -c <NumCPUs/NumNodes>` from a login shell; the actor pinned to
node-a with `RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node`, vLLM on node-b; snapshots of both
nodes every 60 s until `stats.jsonl` has 2 rows; node-local FA4 CuTe cache `RR_FA4_CACHE`, used by
both strict arms (both trees carry round 1). SB is the first strict run, so its vLLM node starts
cold: report its capture time as cold.

`RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES` must be **unset** everywhere (the after tree's default
schedule is the one under test). The probe records it on both nodes and the check fails a run that
sets it.

## Step 0: prepare (login node, no GPU)

1. Check out both trees on the shared filesystem (fresh clones or worktrees, never a tree installed
   with `pip install -e`):
   ```bash
   git clone -b handoff/h100-rfc872-t22-strict-perf-20261201 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-after"
   git clone -b handoff/h100-areal-rerun-20261129 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-before"
   git -C "$RR_OUT/trees/rlk-before" checkout --detach 75d229a58
   ```
   Run the scripts from `$RR_OUT/trees/rlk-after/h100-handoff/rfc872-t22-strict-perf-20261201/`.
2. Set, and keep for the whole run: `AREAL_BUNDLE` and `RR_BUNDLE_SCRIPTS` (the same bundle as the
   2026-11-29 re-run), `RR_OUT` (a new output root on the shared filesystem, not under the home quota).
3. The bundle's `PYTHONPATH` check of the 2026-11-29 re-run (step 0.3) found nothing to change; repeat
   the `grep` and stop if it now finds a `PYTHONPATH` line.

## Step 1: build and GPU checks (in the allocation)

```bash
bash rr_build.sh <JOB>        # both trees; $RR_OUT/build/build-check.txt must end with BUILD OK
bash rr_gpu_checks.sh <JOB>   # tier 0; must exit 0
```

`build-check.txt` must show `task22_python True task22_c_ext True` for after and `False False` for
before, and `round1_fast_path True` for both. If either step fails, stop and report.

## Step 2: run

```bash
bash rr_queue.sh <JOB>            # tiers B D C
bash rr_queue.sh <JOB> E          # optional, only if time remains
```

Same rules as the 2026-11-29 re-run: start from a plain login shell in tmux (no `SLURM_*` step
variables), one run at a time, each run cancels only its own `rr_*` steps, no `ray stop` / `pkill`,
never touch other users' processes, tell the coordinator when the queue starts and when it ends or
stops. The queue stops at the first run that is not `TRUSTED`, or when the next run does not fit.

**What `TRUSTED` means** (`rr_check.py`): everything the 2026-11-29 check gates (trainer exit 0, one
`stats.jsonl` row per step, 8 GPUs and the expected tree on both nodes and in the driver, actor on
node-a and vLLM on node-b, every snapshotted process importing that tree, fused-RoPE evidence on all
4 actor ranks for fused runs), plus:

- **strict runs: verdict PASS with 0 mismatching tokens (sync) or 0 same-version mismatches (async).**
  This is the task-22 acceptance gate: the after arm must keep zero same-version mismatches;
- the task-22 code is on both nodes exactly in after runs (Python and `_C`);
- no node sets `RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES`.

Timings, capture time and profile ranges are recorded, not gated. The numbers are judged by the owner
session.

## Step 3: return the results

On `handoff/h100-rfc872-t22-strict-perf-results-20261201`, created from the tip of this branch, add
`h100-handoff/rfc872-t22-strict-perf-20261201-results/`:

- `SUMMARY.md`: the allocation (nodes as node-a/node-b, NumCPUs, start and end in UTC), step 0
  findings, `build/build-check.txt`, the last lines of `gpu-checks/gpu-checks.log`, the output of
  `python3 rr_table.py "$RR_OUT/runs"` pasted unchanged, deviations if any. Data only.
- `gpu-checks/` (all files), `build/`, `rr.log`.
- `runs/<id>/` per run, as in the 2026-11-29 re-run: everything `rr_run.sh` wrote outside `run/`; from
  `run/`: `REPORT.md`, `perf.json`, `summary.json`, `spec.json`, `driver-import.txt`,
  `<arm>/{run.json, stats.jsonl, config.yaml, trainer.log, rollout.log, profile/}` and
  `<arm>/fileroot/**/*.log`. Leave out `rollout/*.jsonl`, `readback/`, `name_resolve/`, `*.lock`.
- `not-green/<id>/` for failed attempts, each with a one-line reason.

Before pushing, **redact as for the 2026-11-29 results**: user, group, paths, job ids, node names,
IPs, GPU UUIDs and host hashes (same placeholders: `<USER>`, `<WORK>`, `<JOB_1>`, `node-a`/`node-b`,
`<IP>`, `<GPU-UUID>`), the user directory under `fileroot/logs/` renamed to `user`, and `check.json`,
which lists log paths. A segment of a path rule stops at `:` `;` `,` `=` (the 2026-11-29 fix).
Commit with `git commit -s`, without AI attribution. Push fast-forward only, never force.

## Known pitfalls

All of the 2026-11-29 list apply (`verify run` exits 0 on a failed native run; exported `CUDA_HOME`;
stale Ray clusters; worker import time; `/tmp` cleared between jobs). In addition:

- The before tree must be at `75d229a58` exactly; `rr_build.sh` refuses anything else.
- If the two-shot test hangs (it spawns 2 and 4 processes on node-a), cancel only the `rr_gpu_checks`
  step, keep its log and report; do not start the queue.

## Round 2: async repeat (tier R, 2026-12-04)

Round 1 (results `0fa6d97de`) was complete; its only open number is the async row, which has one
run per arm and one 30 s `rollout_complete` callback timeout in YA. Round 2 repeats the async strict
pair, before first (round 1 ran after first). About 50 min of one 2 x 4 H100 allocation, this
account only.

1. Step 0 as above. The round-1 `$RR_OUT` and trees may be reused if they are still there (the queue
   skips runs already `TRUSTED`); otherwise clone both trees again as in step 0.1.
2. `bash rr_build.sh <JOB>`: `build-check.txt` must end with `BUILD OK` and show the same flags as
   round 1 (after: `task22_python True task22_c_ext True`; before: `False False`). Tier 0 is not
   repeated.
3. `bash rr_queue.sh <JOB> R`. Same rules and the same `TRUSTED` gate as round 1.
4. Return on the same results branch, in a new folder
   `h100-handoff/rfc872-t22-strict-perf-20261201-results-r2/`: `SUMMARY.md` (allocation, build check,
   the output of `python3 rr_table.py "$RR_OUT/runs"` for all runs in `$RR_OUT`, unchanged,
   deviations), `build/`, `rr.log`, and `runs/YB2-*/`, `runs/YA2-*/` with the file set of step 3.
   Redact as in step 3. Leave round 1's folder unchanged.

## Round 3: the #907 review fix (2026-12-08)

The #907 review (eager fast path vs the custom-op contract) changed the fast path: it now runs only
under `torch.inference_mode()`, bumps the version counter of mutated tensors like the dispatcher,
sends forward AD, `TorchFunctionMode` and unchecked tensor subclasses to the registered op, and admits
vLLM's parameter classes only after a check (the body then runs under `DisableTorchFunctionSubclass`).
CPU and B200 tests are green. Round 3 checks what B200 cannot: the SM90 GEMM and FFN kernels behind the
fast path, the bundle's vLLM passing the parameter check, and the real AReaL rollout, which must keep
the round-1/2 results (zero mismatches, strict vs fused native within the earlier numbers).

| tree | branch | content |
|---|---|---|
| fix | `handoff/h100-rfc872-t22-review-fix-20261208` (this branch) | after + the review fix (`684e4cdbd`, merged as `60ff15493`) + round-3 scripts |
| after | `handoff/h100-rfc872-t22-strict-perf-20261201` @ `1cafdb26d` | rounds 1 and 2, unchanged (task 22 at `16b646808`) |
| results | `handoff/h100-rfc872-t22-review-fix-results-20261208` | expected back, created from the tip of this branch, fast-forward only |

The round-1 "before" tree is not used. About **2.5 h of one 2 x 4 H100 allocation** (builds 5 min with
`ninja`, 30 min without; tier 0F 20 min; F 56 min; H 54 min), this account only. With 1.5 h, run 0F and F.

| tier | runs | what for | est. min |
|---|---|---|---:|
| 0F | `rr_gpu_checks_r3.sh` on node-a, fix tree | two-shot test (now with the fast-path contract on the real collective), fast-path + vLLM-parameter tests against the bundle's vLLM, SM90 linear-wrapper tests, `rr_fastpath_sm90.py` (every strict op's fast path vs `torch.ops.rl_kernel`, bitwise, plain and vLLM weights, Qwen3-8B TP4 shapes, tokens 1/65/1024; staging op version bump). Recorded: host harness and vLLM-weight per-call cost, fix vs after. **Gate: exit 0** | 20 |
| F | SF fix, SA3 after, SN3 native fused (fix tree): sync, 10 steps | sync strict fix vs after vs native in one allocation | 56 |
| H | YF fix, YA3 after, YN3 native fused (fix tree): async, 10 steps, `--max-offpolicyness 1` | the async rows | 54 |

1. Step 0 as in round 1, with a **new** `RR_OUT`, and the two trees:
   ```bash
   git clone -b handoff/h100-rfc872-t22-review-fix-20261208 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-fix"
   git clone -b handoff/h100-rfc872-t22-strict-perf-20261201 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-after"
   git -C "$RR_OUT/trees/rlk-after" checkout --detach 1cafdb26d
   ```
   Run the scripts from `$RR_OUT/trees/rlk-fix/h100-handoff/rfc872-t22-strict-perf-20261201/` (the fix
   tree's copy: `rr_run.sh` knows the `fix` tree, `rr_probe.py` / `rr_check.py` gate the review fix).
2. `bash rr_build_r3.sh <JOB>`: builds both trees with `KERNEL_ALIGN_DET_GEMM_SM90=1` (the SM90 GEMM
   kernels for tier 0F; the strict arms keep `RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk` from
   `launch.py` and do not call them). `$RR_OUT/build/build-check-r3.txt` must end with `BUILD OK`
   (fix: `task22_python True task22_c_ext True review_fix True det_gemm_sm90 True`; after:
   `... review_fix False det_gemm_sm90 True`).
3. `bash rr_gpu_checks_r3.sh <JOB>`: exports `CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`
   for its own steps only (the staging-FFN rows write through cuBLASLt); must exit 0. If it fails,
   stop and report; do not start the queue.
4. `bash rr_queue.sh <JOB> F H`. Same rules and the same `TRUSTED` gate as round 1, plus, from the
   probe on both nodes: the review fix is present exactly in fix-tree runs, and in those the node's
   vLLM parameter classes pass the registration check (`vllm_params_transparent: true`).
5. Return on `handoff/h100-rfc872-t22-review-fix-results-20261208` (created from the tip of this
   branch) in `h100-handoff/rfc872-t22-strict-perf-20261201-results-r3/`: `SUMMARY.md` (allocation,
   `build-check-r3.txt`, the last lines of `gpu-checks-r3/gpu-checks.log`, the output of
   `python3 rr_table.py "$RR_OUT/runs"` unchanged, deviations), `gpu-checks-r3/` (all files), `build/`,
   `rr.log`, `runs/SF-*`, `SA3-*`, `SN3-*`, `YF-*`, `YA3-*`, `YN3-*` with the file set of step 3 of
   round 1. Redact as in round 1. Commit with `git commit -s`, no AI attribution; push fast-forward only.
