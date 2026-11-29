# vLLM CUDA graph capture of the RL-Kernel arm, G1–G4 (2026-11-29 03:36–04:19Z)

The question: was the slow capture of the original r4 (117 s, which missed the 300 s health check) caused by the placement, or by a cold FA4 CuTe JIT cache?

**Setup:**
- Hardware: one 2 × 4 H100 allocation (`<JOB_1>`, the job of attempt 3 and R1), held only by this account; node labels `node-a` / `node-b` as before.
- Run spec: `--arms rlkernel --steps 2`, sync, `--vllm-execution graph`; model, data and bundle as in attempt 3.
- Launch as in R1: Ray head (node-a), worker (node-b) and driver (node-a) are separate top-level `srun --overlap --ntasks=1` steps, started from a plain login shell. Each step has the job's full 64 CPUs (`step-*.txt`, `job-cpus-tres.txt`).
- A fresh Ray cluster per run. No `CUDA_HOME`. The driver runs from the run's output directory. Default 300 s health timeout.
- The actor is pinned with `RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node`, so vLLM runs on the node without the actor.
- `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` is set explicitly, in the driver's environment, to node-local directories (`/tmp/<series>/cute-g12`, `/tmp/<series>/cute-g34`). Both directories were created empty on both nodes before G1 and G3. `run.json` `arm_env` shows the directory and `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1` in every run (`G*/trust.txt`).

Bundle, recorded once (`rlkernel-build.txt`):
- RL-Kernel is the bundle's uncommitted tree: `feat/areal-cuda-graph-perf` on `main` `beb306ab`. The bundle directory is not a git checkout.
- `_C` is the bundle's own build, and `rope_apply_sm90` is present.

| run | vLLM on | cache | trust (returncode, stats rows) | health | capture | capture progress, first → last | init engine | cache files after, vLLM node / actor node |
|---|---|---|---|---|---|---|---|---|
| G1 | node-a (the driver's node) | cold (new dir) | 0, 2 | healthy (waited 120 s + a few s; limit 300 s) | **20 s** | 0/128 → 128/128 in 18 s, 6.95 it/s | 36.9 s | 2 (99.5 KB) / 10 (347 KB) |
| G2 | node-a | warm (G1's dir) | 0, 2 | healthy | **20 s** | → 128/128 in 18 s, 6.92 it/s | | unchanged: 2 / 10 |
| G3 | node-b (the other node) | cold (new dir) | 0, 2 | healthy | **20 s** | → 128/128 in 18 s, 6.86 it/s | | 2 (99.5 KB) / 10 (347 KB) |
| G4 | node-b | warm (G3's dir) | 0, 2 | healthy | **19 s** | → 128/128 in 17 s, 7.12 it/s | | unchanged: 2 / 10 |

- The timelines (`G*/timeline.txt`) are from `rollout.log`: EngineCore start, `Profiling CUDA graph memory: FULL=128`, the first and last `Capturing CUDA graphs (decode, FULL)` progress lines, `Graph capturing finished in N secs`, and the "Still waiting for inference server … to become healthy" lines.
- The vLLM node is read from the inference server address in `rollout.log` (redacted here), matching the placement: node-a in G1/G2, node-b in G3/G4.
- Cache directories (`G*/cache-node-{a,b}.txt`): before G1 and G3, 0 files on both nodes. After the cold runs, the vLLM node holds 2 files and the actor node 10. The warm runs add nothing.
- Snapshots on both nodes every 30 s from the driver start until the capture finished (`G*/snap/`): process args, `nlwp`, `taskset` / `Cpus_allowed_list`, `Mems_allowed_list`, `uptime` and the top 10 processes by CPU.

Reference: about 25 s without the cache, 19–20 s with a warm one.

The rerun start condition is met. G3 and G4 (vLLM off the driver's node) both finished, ran healthy, wrote their stats rows, and captured in 20 s and 19 s, both at most 60 s.

Data only; the conclusion is the owner session's.

Files: `G1/` … `G4/` (`run/` the verify output with `fileroot/logs/user/…`, `driver.log`, `step-{head,worker,driver}.txt`, `ray-probe.txt`, `trust.txt`, `timeline.txt`, `cache-node-{a,b}.txt`, `snap/`, `logs/` Ray head/worker), `job-cpus-tres.txt`, `launch-shell-slurm-env-{before,after}.txt` (both empty), `series-node-{a,b}.txt`, `rlkernel-build.txt`, `cancelled-steps.txt`, and the launcher `rootcause/scripts/areal_gc.sh`. Redacted as before; the md5 host prefixes in `host=` lines are replaced by `node-a` / `node-b`.
