# H100 joint AReaL re-run: partial results (2026-11-29)

Data only; the conclusions are the owner session's. The queue stopped at the first run, as the runbook asks.

## Allocation
- `<JOB_3>`: 2 nodes (node-a, node-b), 4 H100 each, exclusive; NumCPUs=184 (92 per node used, `cpus/task=92`).
- Start 2026-11-29 06:38Z, end 22:38Z. The re-run ran 06:41–06:55Z; only this job was on both nodes and no other step ran.

## Step 0 (`step0/step0.txt`)
- `grep -n PYTHONPATH` over the bundle's `activate.sh`, `start_ray.sh` and `cluster_env.sh`: no match (exit 1), so `RR_START_RAY` was not changed.
- The bundle venv without `PYTHONPATH` imports `rl_engine` from the bundle's own `RL-Kernel-areal` checkout (documentation only).

## Build (`build/build-check.txt`)
```
round1 tree: 25617bba1 (code = 9e06492bc)
before tree: 05bf54f31
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 139
round1 25617bba1 _C sha256 2a192c1ada16de3f round1_fast_path True
before 05bf54f31 _C sha256 2a192c1ada16de3f round1_fast_path False
BUILD OK
```

## `python3 rr_table.py "$RR_OUT/runs"` (run before A1 was moved to `not-green/`)
| run | verdict | arm | mode | fusion | actor node | steps | train_step | recompute_logp | step | rollout | update_weights | startup s | capture s | consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-pair-actor-head | NOT_TRUSTED | native | sync |  | head | 4 | 8.259 | 4.163 | 27.63 | 12.42 | 1.94 | 441 | 7 | REPORT_ONLY, 0 of 516866 differ |

Profiles (rank 0, actor version 3; GPU time of each range in seconds):

| run | call | device kernels | rope | attention | mlp | lm_head | det all_reduce |
|---|---|---:|---:|---:|---:|---:|---:|

Fused-RoPE evidence (largest per-file line count = actor ranks seen; 4 expected):


## Not green
- `not-green/A1-pair-actor-head/`: `driver_exit=0`, 4 stats rows, `check_exit=1`, verdict **NOT_TRUSTED**. The one problem in `check.json`:
  `processes use different PYTHONPATH heads: ['<BUNDLE>/AReaL', '<WORK>/areal-rerun/trees/rlk-round1']`.
  - The snapshots (`snap/node-a.txt`, `snap/node-b.txt`) show where the second head comes from: the AReaL `rpc_server` workers (roles actor, rollout, eval; 72 such process entries on node-a, 35 on node-b) run with
    `PYTHONPATH=<BUNDLE>/AReaL:<BUNDLE>/AReaL/examples/math:<BUNDLE>/AReaL/.venv/.../ray/thirdparty_files:<WORK>/areal-rerun/trees/rlk-round1:...`,
    so the round1 tree is 4th, not 1st. Neither `AReaL/` nor `AReaL/examples/math/` contains an `rl_engine` package. The other processes have the round1 tree first.
  - `probe.json`: both nodes report `tree_id` `round1 25617bba1`, `pythonpath_first` true, `c_ext` true; `run/driver-import.txt`: the driver imported `rl_engine` from the round1 tree.
  - It was not rerun and no workaround was tried. The rest of the queue (A B C1 D C2, then E) did not start.

## Deviations
- The arm has no `rollout.log` at `run/native/`; the rollout logs are under `run/native/fileroot/**/` (copied with the other `*.log`).
- Left out as the runbook says: `rollout/*.jsonl`, `name_resolve/`, `*.lock`.
