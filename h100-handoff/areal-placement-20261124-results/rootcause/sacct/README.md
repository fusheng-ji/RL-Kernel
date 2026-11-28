# CPU allocation of the original AReaL jobs (sacct, read only)

Read on the login node on 2026-11-28: no GPU used, no job submitted. There is one file per job, holding the two `sacct` commands that were asked for, then the full `SubmitLine` (`-P`, not truncated), then a step table with end times (`-P`), then `scontrol show job`. Only `<JOB_1>` is still in Slurm; for the others, `scontrol` answers `Invalid job id specified`, kept as it is. **sacct times are local time (UTC+1).**

Job ids: `<JOB_O1>`…`<JOB_O4>` are the original jobs, numbered in submit order. `<JOB_O1>` and `<JOB_O2>` were submitted in the same second and are ordered by job id. `<JOB_1>` is the job of JOB_X, attempt 3 and R1. JOB_Y (`<JOB_2>`) never started and is not attempt 3's job. Step numbers are kept.

## Node labels

| Label | Node | Role in these runs |
|---|---|---|
| `node-rh` | the release's Ray head + driver node (`HEAD_NODE` default in the release's `diagnostics/restart_ray.sh`) | Ray head + driver (baseline, r3-ropefusion) |
| `node-rw` | the release's Ray worker node (`WORKER_NODE` default there) | Ray worker (baseline, r3-ropefusion) |
| `node-x1` | the second original GPU job's first node | Ray head + driver (r3-nodecheck, r4-pinned); Ray worker in r5 |
| `node-x2` | the second original GPU job's other node | Ray worker (r3-nodecheck, r4-pinned, r5) |
| `cpu-node-r` | the CPU node of r5 | Ray head + driver (r5) |
| `node-a`, `node-b` | JOB_X's two nodes | Ray head + driver, Ray worker (attempt 3, R1) |

All seven labels are different machines. JOB_X's two nodes are not any of the original nodes. The release's own node labels were not reused, because they keep the real node numbers.

## Jobs and runs

| Run (train s) | Job | How it was identified | `-c` at submit | Job AllocCPUS | Ray head step: node, AllocCPUS | Ray worker step: node, AllocCPUS | Driver step: node, AllocCPUS |
|---|---|---|---|---|---|---|---|
| published native sync baseline, actor on the driver node (38.47) | `<JOB_O1>` | (a) | `--cpus-per-task=64` (SubmitLine and the sbatch script's `#SBATCH`) | 128 (2 × 64) | `.100` node-rh, 64 | `.101` node-rw, 64 | `.106` node-rh, 64 |
| r3-ropefusion, actor on the driver node (15.20) | `<JOB_O1>` | (b) | as above | 128 | `.203` node-rh, 64 | `.204` node-rw, 64 | `.207` node-rh, 64 |
| r3-nodecheck (5.34) | `<JOB_O2>` | (c) | `--cpus-per-task=64` | 128 (2 × 64) | `.209` node-x1, 64 | `.210` node-x2, 64 | `.212` node-x1, 64 |
| r4-pinned (8.16) | `<JOB_O2>` | (d) | as above | 128 | `.222` node-x1, 64 | `.223` node-x2, 64 | `.225` node-x1, 64 |
| r5-driveroff, driver on a CPU node (7.01) | `<JOB_O4>` (CPU) + `<JOB_O2>` (GPU) | (e) | `<JOB_O4>`: `-c 4`; `<JOB_O2>`: `--cpus-per-task=64` | `<JOB_O4>` 4; `<JOB_O2>` 128 | `<JOB_O4>.1` cpu-node-r, 4 | `<JOB_O2>.234` node-x1, 64 and `<JOB_O2>.235` node-x2, 64 | `<JOB_O4>.3` cpu-node-r, 4 |
| none | `<JOB_O3>` (CPU) | (f) | `-c 4` | 4 | no step | | |
| attempt 3 L1, for comparison (8.218) | `<JOB_1>` | (g) | `--cpus-per-task=64` | 128 (2 × 64) | `.219` node-a, 64 | `.220` node-b, 64 | `.222` node-a, 64, launched inside the outer step `.217` (`-c 64 --gres=none`, node-a, 64) |
| R1, for comparison (8.321) | `<JOB_1>` | (h) | as above | 128 | `.249` node-a, 64 | `.251` node-b, 64 | `.252` node-a, 64 |

Every Ray head, worker and driver step on a GPU node has AllocCPUS 64, the job's `CPUs/Task`. The only smaller steps in these runs are r5's two steps on the 4-CPU CPU job.

## How each job was identified

The run directories were matched to their `train_step` value in `perf.json`. The Ray head each driver joined comes from its log line `Connecting to existing Ray cluster at address: <address>`, with the address resolved to a node on the cluster (the addresses are not in this file). Each step was then matched to the run by its node and its start and end times (local time). The long-running step on the head node is the Ray head, the long-running step on the other node is the worker, and the step whose start and end bracket the run directory's files is the driver. The shell history has no `srun` or `sbatch` line for these runs, so it was not used.

- (a) Run directory `S3-sync-graph` of the 2026-11-22 output root: native `train_step` 38.47. `STATUS.txt` records `run_all.sh --from S2` at 2026-11-22 04:29:05 local. The driver joined the Ray head on node-rh, and the logs contain only node-rh and node-rw addresses. Driver step `.106` (04:28:49–07:39:59) ran `run_all` S2–S6 in a single step; S3 was 04:45–05:37 local. Head `.100` and worker `.101` ran from 04:25 to 18:05.
- (b) `rlkg-r3` `S3-sync-ropefusion`: native `train_step` 15.20. The bundle's `<BUNDLE_SCRIPTS_DIR>/r3_runs.sh` binds its cluster `a` to this job and node-rh. The driver joined node-rh. Driver step `.207` ran 22:40:25–22:58:27 local, and the run directory's files are dated 22:42–22:58 local. Head `.203` and worker `.204` ran 22:37–23:38.
- (c) `rlkg-r3-…-nodecheck` `S3-sync-ropefusion-B`: native `train_step` 5.34. The driver joined node-x1, and the logs contain only node-x1 and node-x2 addresses. Driver `.212` ran 23:11:53–23:23:37 local, against files dated 23:13–23:23. Head `.209` and worker `.210` ran 23:10–23:39.
- (d) `rlkg-r4-clean` `S3-sync-native-pinned`: native `train_step` 8.16. The driver joined node-x1. Driver `.225` ran 23:48:29–00:01:09 local, against files dated 23:50–00:01. Head `.222` and worker `.223` ran 23:46–00:13.
- (e) `rlkg-r5-driveroff` `S3-sync-rlk-driveroff`: rlkernel arm, `train_step` 7.01. The driver joined the Ray head at cpu-node-r's address, and its log starts at 00:22:38 local. On the CPU job, step `.1` (00:21:09–00:36:13) is the long-running step, taken as the Ray head, and `.3` (00:22:23–00:35:06) is the driver. `.0`, `.2` and `.4` are short probes of a few seconds. The GPU workers are `<JOB_O2>.234` and `.235` (00:21:34–00:35:48 and –00:35:52), one on each GPU node. The logs contain only cpu-node-r, node-x1 and node-x2 addresses.
- (f) A CPU job with the same name as `<JOB_O4>` (`rlk-drv-probe`), submitted 2 min earlier and cancelled after 1:41 min. It has no step, so no run used it. It is not matched to a run.
- (g) Attempt 3 of this results branch (`C/`). The step names are the scheduler's (`areal_ray_head_L1-actor-on-driver`, `areal_ray_worker_…`), and the driver is the next step on node-a.
- (h) R1 (`rootcause/R1/`). Step names `areal_rc_head`, `areal_rc_worker`, `areal_rc_driver`.

Data only; the conclusion is the owner session's.
