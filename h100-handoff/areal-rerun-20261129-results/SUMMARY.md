# H100 joint AReaL re-run: results (2026-11-29, interim: queue stopped at S1)

Data only; the conclusions are the owner session's. The queue first stopped at A1 (NOT_TRUSTED under the old PYTHONPATH rule). With runbook `5e2145b03`, A1 was re-checked in place and is TRUSTED, and the queue was restarted at 14:05:46Z. A2 is TRUSTED. **The queue stopped again at S1-sync-native (14:32:27Z, NOT_TRUSTED)**; nothing was rerun, and the owner session decides how to go on. This is an interim push.

## Allocation
- `<JOB_3>`: 2 nodes (node-a, node-b), 4 H100 each, exclusive; NumCPUs=184 (92 per node used, `cpus/task=92`).
- Start 2026-11-29 06:38Z, end 22:38Z. A1 ran 06:43–06:55Z; the queue was restarted at 14:05:46Z and stopped at 14:32:27Z. Before each start only this job was on both nodes and no other step ran (`rr.log`).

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

## Runbook update to `5e2145b03` (no rebuild)
- `git ls-remote`: `handoff/h100-areal-rerun-20261129` at `5e2145b034e451cdaaf88da9af2b1c01eba9ba18`. `git -C $RR_TREE_R1 pull --ff-only` from `25617bba1`; it changed only `h100-handoff/areal-rerun-20261129/` (`README.md`, `rr_check.py`, `rr_env.sh`).
- `git diff --stat 25617bba1 HEAD -- rl_engine csrc setup.py build_tools pyproject.toml`: empty. `RLK_TREE_ID` (`round1 25617bba1`) and the built `_C` were kept.

## `python3 rr_table.py "$RR_OUT/runs"` (after S1, 14:32Z)
| run | verdict | arm | mode | fusion | actor node | steps | train_step | recompute_logp | step | rollout | update_weights | startup s | capture s | consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-pair-actor-head | TRUSTED | native | sync |  | head | 4 | 8.259 | 4.163 | 27.63 | 12.42 | 1.94 | 441 | 7 | REPORT_ONLY, 0 of 516866 differ |
| A2-pair-actor-worker | TRUSTED | native | sync |  | worker | 4 | 8.172 | 4.125 | 26.99 | 11.97 | 1.89 | 462 | 7 | REPORT_ONLY, 0 of 517613 differ |
| S1-sync-native | NOT_TRUSTED | native | sync |  | head | 10 | 8.213 | 4.160 | 27.02 | 11.89 | 1.92 | 442 | 7 | REPORT_ONLY, 796235 of 1262068 differ |

Profiles (rank 0, actor version 3; GPU time of each range in seconds):

| run | call | device kernels | rope | attention | mlp | lm_head | det all_reduce |
|---|---|---:|---:|---:|---:|---:|---:|

Fused-RoPE evidence (largest per-file line count = actor ranks seen; 4 expected):

**A1:** A1 failed only the old rule that every process must have the same first PYTHONPATH entry. That rule was wrong for AReaL's rpc_server workers, which put their own dirs, none containing rl_engine, ahead of the tree. Runbook 5e2145b03 gates on where rl_engine actually resolves instead. A1 re-checked in place, no rerun, code and build unchanged.

- `runs/A1-pair-actor-head/check.json`: the new `rr_check.py`, verdict `TRUSTED`, `problems` empty. Per node: `pythonpath_heads` still 2 (the bundle's `AReaL/` and the tree), `rl_engine_roots` only the round1 tree, `rl_engine_tree_ids` `round1 25617bba1`.
  - `c_ext_mapped` and `c_ext_tree_ids` are empty and `cwd_rl_engine` is `{}` on both nodes: A1's snapshots were taken with the old `rr_env.sh`, which did not record the `maps` / `cwd` lines.
- `runs/A1-pair-actor-head/check-old-rule.json`: the old check (NOT_TRUSTED), kept as it was. `not-green-reason-old-rule.txt` is the one-line reason written when A1 was moved to `not-green/`.

## S1-sync-native: NOT_TRUSTED (queue stopped)
- `runs/S1-sync-native/`: `driver_exit=0`, 10 stats rows, `check_exit=1`. Kept in `runs/`, not moved to `not-green/`, until the owner session decides. The one problem in `check.json`: `actor not seen on node-a only (a/b): 0/0`.
- `rr_check.py` counts an actor process only if it is an `rpc_server` with `--role actor`. A1 and A2 had them (node-a 12 actor pids in A1; 60 `--role actor` entries on the actor node in A2). None of node-a's 8 S1 snapshots (14:19–14:27Z) has any `rpc_server` process; node-b has `rpc_server` with roles rollout (24 entries) and eval (6), and 16 vLLM pids.
- In node-a's last snapshot (14:27:11Z), the top 4 processes by CPU are 4 processes named `python` (about 29 % CPU each, 115–127 threads). The snapshot records only processes whose command line matches `rpc_server|ray::|vllm|run_trainer|raylet|gcs_server`, so their command line, `PYTHONPATH`, `maps` and `cwd` are not in it.
- The trainer on node-a (`run_trainer`) has the round1 tree as `PYTHONPATH` and maps the round1 `_C`; `probe.json` reports `round1 25617bba1` and `c_ext` true on both nodes.
- S1 runs with `--native-observe` (A1 and A2 without). Whether its actor ranks start as something other than `rpc_server --role actor` is not shown by these files.

## Deviations
- The arm has no `rollout.log` at `run/native/`; the rollout logs are under `run/native/fileroot/**/` (copied with the other `*.log`).
- Left out as the runbook says: `rollout/*.jsonl`, `name_resolve/`, `*.lock`.
- Redaction fix: in the first push of this branch, the `PYTHONPATH=` lists of the rpc_server processes in `snap/node-a.txt` (72 lines) and `snap/node-b.txt` (35 lines) lost every entry before the first home-directory entry: the generic home-path rule let a path segment run across `:`. The rule now stops a segment at `:` `;` `,` `=`, and both files are regenerated from the raw snapshots with every entry kept, as placeholders.
