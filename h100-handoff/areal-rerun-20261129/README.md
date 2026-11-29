# Joint AReaL re-run on H100: all arms in one layout

The report on `perf/areal-training-overhead-round1` (section "Placement and native fused RoPE
(re-measurement pending)") found two problems in its earlier native numbers. In every earlier run the
native actor shared the driver's node, and native ran without RoPE fusion. Both biased the native arm.
This re-run measures every arm again in one layout, so that the report's tables and figures can be
replaced. It also gives a firmer native baseline with `apply_rope_fusion` on.

Everything here is measurement. Nothing in this directory changes RL-Kernel code.

## Branches

| branch | base | content |
|---|---|---|
| `handoff/h100-areal-rerun-20261129` (this one) | `9e06492bc` (PR head) | this directory only; its RL-Kernel code is round 1, identical to `9e06492bc` |
| `handoff/h100-areal-rerun-before-20261129` | `9e06492bc` | one commit, `05bf54f31`: the "before round 1" build (below) |
| `handoff/h100-areal-rerun-results-20261129` | the tip of this branch | expected back: results, fast-forward only |

**The "before round 1" build (`05bf54f31`).** This is `9e06492bc` with the 8 kernel and host-overhead
modules of round 1 (`41eb09ece`) restored to `41eb09ece^`, which removes round 1 changes 1–6. It also no
longer enables the persistent FA4 CuTe JIT cache (change 7). The AReaL harness is kept at
`9e06492bc`, so both trees take the same `verify run` flags, profiler, Ray role pinning and native
options. csrc/ is identical, so one `_C` build serves both trees.

## Arms and runs

| arm | tree | how |
|---|---|---|
| native | round 1 | `--arms native`; sync runs add `--native-observe` (consistency metrics; timing unchanged, report: 1.00x) |
| native, fused RoPE | round 1 | `--arms native --native-rope-fusion` |
| RL-Kernel before round 1 | before | `--arms rlkernel` |
| RL-Kernel round 1 | round 1 | `--arms rlkernel` |

Every run uses Qwen3-8B / gsm8k, `--scheduler ray --nodes 2 --gpus 4 --vllm-execution graph`, and the
spec defaults (batch 32 × 4 samples, vLLM TP4, Megatron TP4), as in attempt 3 and R1. Each run has one
arm and a fresh Ray cluster.

| tier | runs | what for | est. min |
|---|---|---|---:|
| A | A1 / A2: native sync, 4 steps, actor on the driver's node / on the other node | layout check on these nodes. **Gate: train_step within 5%**, else stop | 30 |
| B | S1 native, S2 native fused, S3 RL-Kernel round 1, S4 RL-Kernel before: sync, 10 steps | main sync table | 88 |
| C1 | P1 native, P2 native fused: sync, 4 steps, `--profile-steps 3` | how much of the earlier 18–20 s RoPE range remains with fusion on | 60 |
| D | Y1 before, Y2 round 1, Y3 native fused, Y4 native: async, 10 steps, `--max-offpolicyness 1` | main async table (reverse order to B) | 82 |
| C2 | P3 RL-Kernel round 1, P4 RL-Kernel before: profiles as C1 | attribution in the same layout | 75 |
| E (optional) | S2b, S1b: repeats of S2 and S1 | run-to-run spread of the native baseline | 33 |

The estimates come from the earlier runs' startup and step times. They include a fresh Ray cluster and
the probe per run, about 2 min.

- `_C` build at the start: about 15 min, or 1–2 min if `ninja` is on PATH.
- **A + B + C1 + D: about 4.6 h with the build. With C2: about 5.9 h. With E: about 6.4 h.**
- Ask for one 2 × 4 H100 allocation of **8 h**, held by this account only (as for the other 2-node work).
  If only 5 h are available, run A B C1 D and leave C2 and E out.
- `rr_queue.sh` checks the remaining time before each run and stops cleanly if the next run does not fit.

**Order relative to the graph-capture re-test G1–G4 (reply (z)): after it.** This layout already
keeps vLLM off the driver's node (below), so it does not depend on G1–G4's answer. But G1–G4 takes at
most 75 min, and if it shows slow capture with vLLM off the driver's node too, the layout here should
change before 6 h are spent on it.

## Layout

This is the layout the report recommends, used in attempt 3 and R1:

- **Fresh Ray per run:** head on node-a, worker on node-b.
  - Both are started with the run's tree first on `PYTHONPATH` (`rr_start_ray.sh`), so every Ray-spawned
    process imports that tree.
  - `rr_probe.py` checks this on both nodes before the driver starts.
- **Full CPUs per step:** the Ray head, worker, driver, probe and snapshot steps are all top-level
  `srun --overlap --ntasks=1 -c <NumCPUs/NumNodes>` steps started from a login shell.
  - The count is read from `scontrol show job`.
  - It is not taken from CPUs/Task, which is 1 on an `--exclusive` job without `--cpus-per-task`.
- **Driver:** runs from the run's output directory. `CUDA_HOME`/`CUDA_PATH` are unset, and the bundle's
  `cluster_env.sh` picks its CUDA 12.9.
- **Fixed actor placement:** `RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node`.
  - The resource is on node-a (head, the driver's node) for every run after the pair, so vLLM runs on
    node-b.
  - `RR_ACTOR_NODE=worker` swaps this, but only if the owner session asks.
  - The pair A1/A2 measures both placements first.
- **Snapshots:** both nodes, every 60 s, from the driver start until `stats.jsonl` has 2 rows.
  - Each records the cpusets, thread counts, `OMP_NUM_THREADS`, `PYTHONPATH`, any mapped
    `rl_engine/_C*.so` and the working directory of the tracked processes.
  - The check reads the actor's node from them.
- **FA4 CuTe cache:** node-local `RR_FA4_CACHE`, the same path on both nodes. Only the round 1 RL-Kernel
  arm uses it. File counts are recorded before and after each run.
  - S3 is the first round 1 run, so its vLLM node starts cold. P3 and Y2 start warm.
  - Report S3's capture time as cold and the others as warm.
  - Do not clear or pre-fill the cache.

## Step 0: prepare (login node, no GPU)

1. Check out the two trees on the shared filesystem. Use fresh clones or worktrees; do not reuse a tree
   that has been installed with `pip install -e`:
   ```bash
   git clone -b handoff/h100-areal-rerun-20261129 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-round1"
   git clone -b handoff/h100-areal-rerun-before-20261129 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-before"
   ```
   Run the scripts from `$RR_OUT/trees/rlk-round1/h100-handoff/areal-rerun-20261129/`.
2. Set, and keep for the whole re-run:
   - `AREAL_BUNDLE`: the bundle used for attempt 3 and R1;
   - `RR_BUNDLE_SCRIPTS`: its directory with `start_ray.sh` and `cluster_env.sh`;
   - `RR_OUT`: an output root on the shared filesystem, not under the home quota.
3. **PYTHONPATH check:**
   ```bash
   grep -n PYTHONPATH "$AREAL_BUNDLE/activate.sh" "$RR_BUNDLE_SCRIPTS"/{start_ray.sh,cluster_env.sh}
   ```
   - If none of them sets it, or none puts an RL-Kernel tree on it, nothing is needed.
   - If one does, copy `start_ray.sh`, add `export PYTHONPATH="$RR_TREE${PYTHONPATH:+:$PYTHONPATH}"`
     after its `source` lines (`rr_start_ray.sh` exports `RR_TREE`), and point `RR_START_RAY` at the copy.
   - Commit the copy and its diff with the results.
4. Record which RL-Kernel the bundle venv would import without `PYTHONPATH`:
   `python -c 'import rl_engine; print(rl_engine.__file__)'`. This only documents the bundle; the runs
   do not use it.

## Step 1: build (in the allocation, about 15 min)

```bash
bash rr_build.sh <JOB>
```

The build runs as one step on node-a, which needs a visible H100 for sm90. It:

- checks that the round 1 tree's code equals `9e06492bc`, that the before tree is at `05bf54f31`, and
  that both trees are clean;
- runs `python setup.py build_ext --inplace` in the round 1 tree and copies `rl_engine/_C*.so` into the
  before tree;
- writes `RLK_TREE_ID` into both trees;
- imports both trees.

`$RR_OUT/build/build-check.txt` must end with `BUILD OK` and show `round1_fast_path True` for round 1
and `False` for before.

## Step 2: run

```bash
bash rr_queue.sh <JOB>            # tiers A B C1 D C2
bash rr_queue.sh <JOB> E          # optional, only if time remains
```

- Start it from a plain login shell, in tmux. Do not start it from a batch script or inside a step: the
  launching shell must have no `SLURM_*` step variables.
- One run at a time. The job must have no other steps when a run starts, and each run cancels only its
  own `rr_*` steps.
- No `ray stop`, no `pkill`, and never touch other users' processes.
- Tell the coordinator when the queue starts and when it ends or stops.

Each run (`rr_run.sh`), in order:

1. records the launching shell's `SLURM_*`, the job's NumCPUs/TRES and the FA4 cache counts;
2. starts Ray and probes it (8 GPUs, and the right tree with a loadable `_C` on both nodes, 12 × 20 s);
3. starts the driver and takes the snapshots;
4. at the first stats row of a fused run, checks the fusion log lines on all 4 actor ranks;
5. stops its steps;
6. writes `check.json` (`rr_check.py`).

The queue stops when:

- a run is not `TRUSTED`: see `problems` in its `check.json`;
- the pair differs by more than 5% (exit 2);
- the next run does not fit into the remaining time (exit 3);
- no stats row appears within 1 h, or a run takes more than `RR_RUN_MAX` (7200 s).

Then report to the coordinator, with the remaining allocation time, and do not improvise a workaround.

- Re-starting the queue skips the runs that are already `TRUSTED`.
- A run that is not trusted has to be moved to `not-green/<id>/` with a one-line reason before the queue
  will continue.
- **A1 from the 2026-11-29 attempt** failed only the old `PYTHONPATH` head rule. Re-check it instead of
  re-running it. It was snapshotted before the fix, so it has no `maps`/`cwd` lines and only the
  `PYTHONPATH` check applies.
  1. Bring the round 1 tree, where the scripts run from, to the fix head. The fix only changes
     `h100-handoff/`, so keep `RLK_TREE_ID` and the built `_C` and do not rebuild. The `diff` below must
     print nothing:
     ```bash
     git -C "$RR_TREE_R1" pull --ff-only
     git -C "$RR_TREE_R1" diff --stat 25617bba1 HEAD -- rl_engine csrc setup.py build_tools pyproject.toml
     ```
  2. Re-check A1 in place:
     ```bash
     A1=$RR_OUT/runs/A1-pair-actor-head
     mv "$RR_OUT/not-green/A1-pair-actor-head" "$A1"
     mv "$A1/check.json" "$A1/check-old-rule.json"
     python3 rr_check.py "$A1" --actor-node head --tree-id "$(cat "$RR_TREE_R1/RLK_TREE_ID")" \
       --cpus "$(sed -n 's/^cpus_per_node_used=//p' "$A1/job-cpus-tres.txt")" > "$A1/check.json"
     ```
  3. If the verdict is `TRUSTED`, restart the queue: it skips A1 and starts A2. Otherwise report and stop.
- **S1 from the 2026-11-29 attempt** stopped with "actor not seen on node-a only (a/b): 0/0". Runs with
  `--native-observe`, RL-Kernel strict, profiles or native RoPE fusion start the actor ranks through
  RL-Kernel's wrapper (`python3 -m rl_engine.integrations.orchestrators.areal.worker … --role actor`,
  `launch.py` `WORKER_CMD`). Its command line does not contain `rpc_server`, so the old snapshot filter
  never recorded those processes. Snapshots and `rr_check.py` now match both commands. S1 cannot be
  re-checked, because its snapshots have no actor processes. Re-run it instead:
  1. `git -C "$RR_TREE_R1" pull --ff-only`, with the same empty code `diff` as above, no rebuild;
  2. move `runs/S1-sync-native` to `not-green/S1-sync-native/` with a one-line reason;
  3. re-check A1 and A2 in place, as in step 2 above (`--actor-node head` for A1, `worker` for A2),
     keeping the old file as `check-before-consistency-fix.json`. Their verdict must stay `TRUSTED`.
     Only the consistency field changes: runs without observe report no mismatch count, and it now
     reads `None` (not measured) instead of 0;
  4. restart the queue. It skips A1 and A2 and starts S1 again.

**What `TRUSTED` means** (`rr_check.py`):

- the trainer exited 0, and `stats.jsonl` has one row per step (`verify run` exits 0 even when a
  native-only run fails);
- the probe saw 8 GPUs and the expected tree on both nodes, and the driver imported that tree;
- the actor processes ran on the expected node and the rollout on the other. Actor ranks are
  `rpc_server --role actor`, or RL-Kernel's `orchestrators.areal.worker --role actor` wrapper;
- every snapshotted process imports `rl_engine` from the expected tree, and the head, worker and
  driver steps have `nproc` = CPUs per node. "Imports from" means three checks:
  - the first `PYTHONPATH` entry that holds `rl_engine/__init__.py` is the tree. The head itself
    is not checked: AReaL's rpc_server workers put `AReaL/`, `AReaL/examples/math` and
    `ray/thirdparty_files` before the tree. Those have no `rl_engine`, and the bundle venv's editable
    `rl_kernel` install loses to any `PYTHONPATH` entry that has one;
  - any mapped `rl_engine/_C*.so` comes from the tree;
  - no working directory holds another tree (`python -m` puts the working directory first);
- the `Ray role resources` line is logged;
- **fused-RoPE runs:** `TransformerConfig.__post_init__ patched`, the TE THD check
  (`apply_rope_fusion=True, TE fused THD rope available`) and `path=fused_thd` from all 4 actor ranks,
  with no other path. Runs without fusion must have none of these lines;
- **RL-Kernel runs:** verdict PASS, with 0 mismatching tokens (sync) or 0 same-version mismatches (async).

Timings, capture time, cpuset sizes, cache counts and profile ranges are recorded, not gated. The
numbers are judged by the owner session.

## Step 3: return the results

On `handoff/h100-areal-rerun-results-20261129`, created from the tip of this branch, add
`h100-handoff/areal-rerun-20261129-results/`:

- `SUMMARY.md`:
  - the allocation (nodes as node-a/node-b, NumCPUs, start and end in UTC);
  - the step 0 findings;
  - `build/build-check.txt`;
  - the output of `python3 rr_table.py "$RR_OUT/runs"` pasted unchanged;
  - deviations, if any.
  Data only; the conclusions are the owner session's.
- `runs/<id>/`, per run: everything `rr_run.sh` wrote outside `run/`, and from `run/`:
  - `REPORT.md`, `perf.json`, `summary.json`, `spec.json`, `driver-import.txt`;
  - `<arm>/{run.json, stats.jsonl, config.yaml, trainer.log, rollout.log, profile/}`;
  - `<arm>/fileroot/**/*.log`.
  Leave out `rollout/*.jsonl`, `readback/`, `name_resolve/` and `*.lock`.
- `not-green/<id>/` for failed attempts, each with a reason; `rr.log`; `build/`.

Before pushing:

- **Redact as before:**
  - user, group, paths, job ids, node names, IPs and GPU UUIDs, using the same placeholders (`<USER>`,
    `<WORK>`, `<JOB_1>`, `node-a`/`node-b`, `<IP>`, `<GPU-UUID>`, …);
  - the user directory under `fileroot/logs/` renamed to `user`;
  - `check.json`, which lists log paths, too.
- Run `stage_push_validate.sh`.
- Commit with `git commit -s`, without AI attribution.
- Push fast-forward only, never force.

## Known pitfalls (from attempt 1–3 and R1)

- `verify run` exits 0 on a failed native run: use `check.json`, not exit codes.
- An exported `CUDA_HOME` from another task makes TE load `libcudart.so.13` next to torch's `.so.12`
  (attempt 2). The scripts unset it. If `Multiple libcudart libraries found` still appears, stop and
  report.
- Stale Ray clusters from earlier runs (attempt 1): every run starts its own and cancels it at the end.
  `rr_run.sh` stops if a cluster is already running.
- Worker import time on the shared filesystem was 17–20 s, under AReaL's 60 s limit. If a worker times
  out, report the import time; do not stage the venv elsewhere without asking.
- `/tmp` can be cleared between jobs. The FA4 cache lives there on purpose, for one allocation only.
