# H100 results: AReaL driver-node slowdown, placement A/B (handoff areal-placement-20261124)

Hardware: 2 nodes × 4 NVIDIA H100 (sm90), one Slurm allocation held by this account only. Every run was an `srun --overlap` step inside that allocation. The Ray head and the driver ran on node-a, and a Ray worker ran on node-b. Run spec (`runs/*/spec.json`, the same for every row): Qwen3-8B, gsm8k, `mode=sync`, `--arms native --steps 4`, batch 32 × 4 samples, vLLM rollout TP4 on one node, Megatron train TP4 on the other node, stock Transformer Engine (no patch, `NVTE_FUSED_ATTN` not set). Times in this file are UTC. Names and timestamps inside the run trees are local time, UTC+1: for example, `native-20261128-054230` is 04:42:30Z, and so are the times printed in the AReaL logs and in `train.log`.

**Result: the driver-node slowdown did not reproduce on H100.** Moving the actor onto the driver node changes `train_step` by 0.7% and the step time by 1.5%, which is inside the 5% acceptance band. None of the three changes in step 3 moves either number by more than 2.5%.

## Conclusion (owner session, 2026-11-28)

**The acceptance check passes, and the root cause was not found.**

- **Acceptance.** The actor sharing the driver's node costs +0.7% in `train_step` (attempt 3: L1 8.218 s vs L2 8.163 s) and +1.9% with the original launch (R1 8.321 s vs L2 8.163 s; R1 is +1.3% vs L1, the same layout launched the other way). Both are inside the 5% band. The `train_step` spread within a run is 0.11–0.20 s (sd of steps 1–3, recomputed from `stats.jsonl`). The ~1.4 s spread mentioned in the Sample size caveat is the step time. So a train difference of about 2% would be visible.
- **Standard layout**, as used in attempt 3 and R1:
  - every Ray head, worker and driver step gets the job's full CPUs (here 64, through `--cpus-per-task=64` at submit, either nested in one `-c 64` step or as top-level steps);
  - a fresh Ray cluster per run;
  - the driver started from the output directory, not the source tree;
  - `CUDA_HOME` not exported;
  - the actor/driver placement fixed, and recorded with a cpuset snapshot of both nodes.
- **Ruled out:**

  | Hypothesis | Evidence |
  |---|---|
  | Node hardware | the original node benchmarks (release NOTES: same GEMM, launch, H2D, all-reduce and CPU-loop numbers on all four original nodes) |
  | Small per-step CPU set | `rootcause/sacct/`: in the original slow runs every Ray head, worker and driver step had AllocCPUS 64, the same as in the fast runs here. `rootcause/R1/`: under this `TaskPlugin=task/cgroup`, AllocCPUS 64 means a 64-CPU cpuset |
  | Other jobs on the same nodes | `rootcause/cotenants.md`: no other job on the original nodes during the slow or the fast windows |
  | Two CUDA runtimes | only attempt 2, through an exported `CUDA_HOME`; stock TE works otherwise |

- **What the original data shows.** Both slow native runs (38.47 s and 15.20 s train) ran in the same job `<JOB_O1>`, with the actor on the same node, node-rh (`rootcause/sacct/README.md`). Among the original runs identified there, the actor never shared the driver's node on any other machine. Here, on two other nodes, it does with no effect. Driver placement as such is therefore not shown to matter. The effect is tied to those original runs. The release NOTES also report slow RL-Kernel vLLM graph capture with vLLM on the driver node in one r4 run (117 s, vs 19 s in r5 with the driver on a CPU node); that run's job was not identified.
- **Not varied, so still open:**
  - the date, and with it the state of the cluster and of the shared filesystem;
  - the AReaL / RL-Kernel bundle at the time: the runs here use a bundle directory of the same name, but whether its contents changed since was not checked;
  - the driver's working directory: the original `run_verify.sh` in the release does `cd "$RLK_ROOT"` (the RL-Kernel source tree), while the runs here start in the output directory;
  - for the 38.47 s baseline only, a Ray cluster that had been up for 13.7 h and had already run S2 (`<JOB_O1>.100`, `.106`).

  None of these can be tested on the current allocation without guessing. Measuring them needs the original nodes or a new occurrence of the slowdown. If it recurs, take the same cpuset/thread snapshots as in R1 while it is slow.

## Placement A/B and changes (attempt 3, `C/`, 2026-11-28 04:40–05:36Z)

Means come from `runs/*/perf.json` → `native.means`. Step 0 is skipped (`skip=1`), so each mean covers steps 1–3.

| Run | actor node | trust (`run.json` returncode, `stats.jsonl` rows) | train_step (s) | step (s) | rollout (s) | recompute_logp (s) | startup (s) | step 1, 2, 3 (s) |
|---|---|---|---|---|---|---|---|---|
| L1 actor on driver | node-a | 0, 4 | 8.218 | 27.25 | 12.12 | 4.19 | 443 | 28.08, 27.01, 26.65 |
| L2 actor off driver | node-b | 0, 4 | 8.163 | 26.84 | 11.91 | 4.11 | 442 | 27.30, 26.39, 26.83 |
| C1 `srun --cpu-bind=none` (head, worker, driver) | node-a | 0, 4 | 8.328 | 27.16 | 11.89 | 4.18 | 453 | 28.08, 26.61, 26.79 |
| C2 driver under `taskset` (see caveat) | node-a | 0, 4 | 8.389 | 27.34 | 11.88 | 4.30 | 439 | 28.05, 27.01, 26.95 |
| C3 `OMP/MKL/OPENBLAS_NUM_THREADS=8` on the driver | node-a | 0, 4 | 8.236 | 27.19 | 12.03 | 4.18 | 447 | 27.93, 26.55, 27.10 |
| C4 driver and Ray head on a CPU node | — | not run | | | | | | |

- **Actor node.** The layout pins the actor to the node that carries the custom Ray resource `rlk_actor_node`: the head for L1 and C1–C3, the worker for L2. Every IP in the published files is `<IP>`, so the logs' addresses cannot show this. The process ids can: the two nodes hand out pids in different ranges. On node-a, the Ray head's session directory carries the pid of its `ray start --head` process: `session_…_2771318` in L1 and `session_…_2790405` in L2. Those values, like the node-a placement snapshots (pids around 2.77M), lie in node-a's range. The vLLM rollout processes (`EngineCore`, `APIServer`, `Worker_TP*` in `trainer.log`) have pids of 1.78M in L1 and 1.79–1.81M in C1–C3, so they ran on the other node (node-b) and the actor on node-a. In L2 they have pids of about 2.80M, so they ran on node-a and the actor on node-b.
- **Baseline for C1–C3.** C1–C3 use L1, the slower of the two layouts. While attempt 3 was running, the scheduler read a field that is not in `stats.jsonl` and fell back to L1 by default (`L-baseline-note.txt`). `L-baseline-verified.txt` checks the choice afterwards against `perf.json`: L1 is the slower layout, so the data picks the same layout.
- **Exit codes.** `verify run` exited 0 in every run (`runs/verify-status.txt`). Following HANDOFF step 1, the gate checks `returncode` and the `stats.jsonl` row count instead (`runs/*/trust.txt`).
- **Sample size.** There are only 3 steady-state steps per run, and the per-step spread within one run (about 1.4 s) is larger than the differences between runs. The data shows no effect above noise. It cannot rule out a small effect.

## Root-cause test R1: L1 launched like the original runs (`rootcause/R1/`, 2026-11-28 16:41–16:54Z; first stats row 552 s after the driver started)

**Question:** was the original slowdown caused by a small per-step CPU set? Only the launch changes; everything else is L1 of attempt 3.

**Launch.** In attempt 3, the Ray head, the worker and the driver ran inside one `-c 64 --gres=none` step. In R1 they are three separate top-level steps, started from a plain login shell, not from a batch script or a step: `srun --jobid=<JOB_1> --overlap -w <node> --ntasks=1`, with no `-c`, `--cpus-per-task`, `--cpu-bind` or `--gres=none`. Each step has only a `-J` name, so that the end of the run cancels only these steps.
- The Ray head runs on node-a with `RAY_NODE_RESOURCES='{"rlk_actor_node": 1}'`, the worker on node-b, and the driver on node-a.
- Arguments are as in attempt 3 (`--arms native --steps 4`, sync, `--vllm-execution graph`; same model, data and bundle). No `CUDA_HOME`, cwd is the output directory, and the Ray cluster is fresh.
- The launch script is `rootcause/scripts/areal_rc_r1.sh`, which uses `areal_run_verify.sh` (both redacted).
- The launching shell had no `SLURM_*` variable before or after the unset (`launch-shell-slurm-env-{before,after}.txt` are empty).

**Recorded:**

| What | Value |
|---|---|
| Slurm (`slurm-config.txt`) | `TaskPlugin=task/cgroup`, `TaskPluginParam=(null type)`, `SelectTypeParameters=CR_CORE_MEMORY`, `ProctrackType=proctrack/cgroup` |
| Job (`job-cpus-tres.txt`) | `NumCPUs=128 NumTasks=2 CPUs/Task=64`, `AllocTRES=cpu=128,mem=1450G,node=2,…,gres/gpu=8` |
| Each step at start (`step-{head,worker,driver}.txt`) | `Cpus_allowed_list 0-15,24-39,48-63,72-87`, `Mems_allowed_list 0-1`, `nproc 64` on the head (node-a), the worker (node-b) and the driver (node-a) |
| Snapshots (`snap/node-{a,b}.txt`) | 8 per node, 16:42–16:50Z, every 60 s from the driver start until `stats.jsonl` had 2 rows |

Every tracked process on both nodes has `Cpus_allowed_list 0-15,24-39,48-63,72-87`, which is **64 CPUs**. That includes the 4 actor `rpc_server` processes (`--role actor`, node-a, `OMP_NUM_THREADS=8`), the vLLM side on node-b (`OMP_NUM_THREADS=32`), the raylets and the `ray::` workers. The 1-minute load average on node-a was 44.5 at the first snapshot, when 96 `ray::IDLE` workers were starting, and 0.9–5.9 after that. On node-b it was 0.6–5.3.

**Result.** `run.json` returncode 0, `stats.jsonl` 4 rows (`trust.txt`); `verify run` exit 0 after 633 s.

| | train_step (s) | step (s) | rollout (s) | recompute_logp (s) | startup (s) | step 1, 2, 3 (s) |
|---|---|---|---|---|---|---|
| R1 (top-level steps) | 8.321 | 27.43 | 12.22 | 4.17 | 469 | 28.31, 27.01, 26.98 |
| attempt 3 L1 (one `-c 64` step) | 8.218 | 27.25 | 12.12 | 4.19 | 443 | 28.08, 27.01, 26.65 |

The actor processes' `Cpus_allowed_list` has 64 CPUs, the same as in attempt 3. These are the data only; the conclusion is the owner session's. R2 was not run.

## HANDOFF checklist

| Item | Result |
|---|---|
| 1. Check the runs | `returncode=0`, 4 rows in `stats.jsonl` for all five runs (`runs/*/trust.txt`) |
| 2. Do not start `verify` from the source tree | not hit: no `Core binary extension (_C) unavailable` in any log |
| 3. Worker import time (`import areal.infra.rpc.rpc_server`) | driver node (node-a): real 16.87 s, user 14.55 s, sys 9.16 s. node-b: real 19.56 s, user 15.10 s, sys 12.05 s. Both are under the 60 s limit; the venv is on the shared filesystem and was not staged to local disk. The driver value is in `logs/C-r3.srun.log`, because bash's `time` keyword writes to the shell's stderr; `import-time-driver.txt` is empty |
| 4. Gradient clipping fallback | the same warning appears in every H100 trainer log: `megatron/core/optimizer/clip_grads.py:32: UserWarning: Transformer Engine and Apex are not installed. Falling back to local implementations…`, so this setup matches |
| 5. Two CUDA runtimes | `te_fused_attention_check.py` was not run separately. Stock TE runs without `Multiple libcudart libraries found` in attempt 3, so no patch is needed and none was applied. Attempt 2 did hit the error, but for a scheduler reason (below), not because of the host linker cache |
| Next 1. Sync native runs, actor on and off the driver | L1, L2 above, logs kept |
| Next 2. taskset, `Cpus_allowed_list`, threads, NUMA | partial, see caveats |
| Next 3. One change per run | C1–C3 run. C4 not run: the allocation has GPU nodes only (`gate-areal_C4.txt`) |

## Caveats

- **The placement snapshot does not cover the actor or vLLM.** `placement-L1-*.txt` and `placement-L2-*.txt` were taken once, 45 s after the driver started and on node-a only. At that point only the Ray processes existed (`ray::IDLE` ×96 with 51 threads each, plus the dashboard and runtime env). They all have `Cpus_allowed_list 0-15,24-39,48-63,72-87`, which is the step's cpuset. No trainer or vLLM process was up yet, so no actor or vLLM cpuset, thread count or NUMA placement was recorded. The L2 actor ran on node-b, which was not sampled at all. No placement snapshot was taken for C1–C3.
- **C2 is not "driver on cores disjoint from the actor".** `areal_pick_driver_cpus.py` found no actor process in the snapshot and fell back to the first 32 allowed CPUs. C2 therefore ran the driver under `taskset -c 0-15,24-39`, a 32-CPU subset that overlaps everything else on node-a. Read C2 as "driver limited to 32 CPUs".
- `ray_step_ids.txt` lists the Ray head and worker Slurm steps that the scheduler cancelled after each run (job id redacted). No `ray stop` or `pkill` was used.

## Failed attempts (`not-green-attempts/`)

- `areal_C_attempt1_stale_ray/` (2026-11-27, ended 23:24Z): scheduler bugs. The head-IP file was written under a name with a doubled `_` (`ray_head_ip__<tag>.txt`) and read under another name, so the driver started without the head address and exited 1 at once (`areal_run_verify.sh: line 4: 1: head ip` in `runs/*/driver.log`). In addition, the Ray clusters of earlier layouts were never stopped, and the readiness probe did not check the GPU count. No `run.json` was written, and the gate line is empty. Not an AReaL result.
- `areal_C_attempt2_cuda_home_leak/` (2026-11-28 04:19–04:40Z): scheduler bug. The schedule exported `CUDA_HOME` pointing at a CUDA 13 toolkit for another task, and the bundle's `cluster_env.sh` sets its CUDA 12.9 only when `CUDA_HOME` is unset. TE loaded `libcudart.so.13` from `CUDA_HOME` next to torch cu129's `.so.12`, and L1/L2 failed in `compute_logp` with `RuntimeError: Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13`. `verify run` still exited 0 (item 1). Attempt 3 unsets `CUDA_HOME` before starting.

## Files

```
C/  gate-areal_done.txt, gate-areal_C4.txt, L-baseline*.txt|.env, import-time-*.txt, placement-L*.txt, ray-probe.txt,
    ray_step_ids.txt, logs/ (Ray head and worker logs per run, C-r3.srun.log),
    runs/<run>/ (driver.log, spec.json, perf.json, summary.json, REPORT.md, trust.txt,
                 native/{run.json, stats.jsonl, trainer.log, config.yaml, fileroot/logs/user/…/*.log})
not-green-attempts/areal_C_attempt1_stale_ray/, areal_C_attempt2_cuda_home_leak/   same layout
```

Not included: AReaL's `name_resolve/` runtime directories, `*.lock` files and the Ray head-IP files. User, group, paths, job ids, node names, IPs and GPU UUIDs are redacted (`<USER>`, `<GROUP>`, `<WORK>`, `<HOME>`, `<PROJECT_FS>`, `<JOB_1>`, `node-a`/`node-b`, `<IP>`, `<GPU-UUID>`). The user-name directory under `fileroot/logs/` is renamed to `user`. The `host=` field in the placement files is the first 6 hex digits of the md5 of the host name.
