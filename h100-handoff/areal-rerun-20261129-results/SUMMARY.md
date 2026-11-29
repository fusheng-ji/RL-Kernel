# H100 joint AReaL re-run: results (2026-11-29)

Data only; the conclusions are the owner session's. **All 16 runs of tiers A, B, C1, D, C2 and E are TRUSTED.** The queue stopped twice on runbook bugs: at A1 (old PYTHONPATH rule; A1 re-checked in place with `5e2145b03`) and at the first S1 (the snapshot filter missed the wrapper-launched actor ranks; S1 re-run with `75d229a58`, the first attempt is in `not-green/S1-sync-native/`).

## Allocation
- `<JOB_3>`: 2 nodes (node-a, node-b), 4 H100 each, exclusive; NumCPUs=184 (92 per node used, `cpus/task=92`).
- Start 2026-11-29 06:38Z, end 22:38Z. A1 ran 06:43–06:55Z. The queue was restarted at 14:05:46Z (A2, first S1; stopped 14:32:27Z) and at 14:39:06Z (S1 re-run through E; done 17:51:17Z with 287 min left). Before each start only this job was on both nodes and no other step ran (`rr.log`).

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

## Runbook updates (no rebuild)
- `5e2145b03` (from `25617bba1`) and `75d229a58` (from `5e2145b03`): both fast-forwards that change only `h100-handoff/areal-rerun-20261129/` (`README.md`, `rr_check.py`, `rr_env.sh`, and `rr_table.py` in `75d229a58`), checked with `git ls-remote` first. After each `git -C $RR_TREE_R1 pull --ff-only`, `git diff --stat 25617bba1 HEAD -- rl_engine csrc setup.py build_tools pyproject.toml` was empty. `RLK_TREE_ID` (`round1 25617bba1`) and the built `_C` were kept.

## `python3 rr_table.py "$RR_OUT/runs"` (after E, 17:51Z)
| run | verdict | arm | mode | fusion | actor node | steps | train_step | recompute_logp | step | rollout | update_weights | startup s | capture s | consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-pair-actor-head | TRUSTED | native | sync |  | head | 4 | 8.259 | 4.163 | 27.63 | 12.42 | 1.94 | 441 | 7 | REPORT_ONLY, mismatch not measured, max abs diff 1.07 |
| A2-pair-actor-worker | TRUSTED | native | sync |  | worker | 4 | 8.172 | 4.125 | 26.99 | 11.97 | 1.89 | 462 | 7 | REPORT_ONLY, mismatch not measured, max abs diff 1.01 |
| P1-profile-native | TRUSTED | native | sync |  | head | 4 | 62.398 | 26.428 | 103.37 | 11.73 | 1.93 | 436 | 7 | REPORT_ONLY, mismatch not measured, max abs diff 0.87 |
| P2-profile-native-fused | TRUSTED | native | sync | fused | head | 4 | 14.820 | 6.075 | 35.48 | 11.78 | 1.92 | 433 | 7 | REPORT_ONLY, mismatch not measured, max abs diff 1.08 |
| P3-profile-rlk-round1 | TRUSTED | rlkernel | sync |  | head | 4 | 15.277 | 6.592 | 38.62 | 13.90 | 1.96 | 457 | 19 | PASS, 0 mismatch |
| P4-profile-rlk-before | TRUSTED | rlkernel | sync |  | head | 4 | 57.819 | 20.501 | 95.52 | 14.37 | 1.92 | 493 | 25 | PASS, 0 mismatch |
| S1-sync-native | TRUSTED | native | sync |  | head | 10 | 8.236 | 4.202 | 26.99 | 11.76 | 1.92 | 439 | 7 | REPORT_ONLY, 787694 of 1265340 differ |
| S1b-sync-native-repeat | TRUSTED | native | sync |  | head | 10 | 8.321 | 4.128 | 26.95 | 11.75 | 1.92 | 436 | 8 | REPORT_ONLY, 807650 of 1279412 differ |
| S2-sync-native-fused | TRUSTED | native | sync | fused | head | 10 | 5.406 | 2.262 | 21.98 | 11.55 | 1.91 | 433 | 7 | REPORT_ONLY, 806236 of 1274889 differ |
| S2b-sync-native-fused-repeat | TRUSTED | native | sync | fused | head | 10 | 5.353 | 2.248 | 22.03 | 11.67 | 1.92 | 434 | 7 | REPORT_ONLY, 829609 of 1274794 differ |
| S3-sync-rlk-round1 | TRUSTED | rlkernel | sync |  | head | 10 | 6.853 | 2.833 | 26.16 | 13.68 | 1.94 | 480 | 19 | PASS, 0 mismatch |
| S4-sync-rlk-before | TRUSTED | rlkernel | sync |  | head | 10 | 11.782 | 5.902 | 35.05 | 14.58 | 1.93 | 492 | 25 | PASS, 0 mismatch |
| Y1-async-rlk-before | TRUSTED | rlkernel | async |  | head | 10 | 11.765 | 5.999 | 20.58 | 0.00 | 1.94 | 496 | 24 | PASS, 0 same-mismatch |
| Y2-async-rlk-round1 | TRUSTED | rlkernel | async |  | head | 10 | 6.913 | 2.975 | 20.90 | 7.21 | 2.85 | 456 | 19 | PASS, 0 same-mismatch |
| Y3-async-native-fused | TRUSTED | native | async | fused | head | 10 | 5.378 | 2.376 | 16.52 | 4.51 | 3.38 | 432 | 7 | REPORT_ONLY, 806533 of 1279466 differ |
| Y4-async-native | TRUSTED | native | async |  | head | 10 | 8.247 | 4.364 | 16.97 | 1.53 | 1.97 | 438 | 8 | REPORT_ONLY, 783353 of 1270345 differ |

Profiles (rank 0, actor version 3; GPU time of each range in seconds):

| run | call | device kernels | rope | attention | mlp | lm_head | det all_reduce |
|---|---|---:|---:|---:|---:|---:|---:|
| P1-profile-native | forward_batch-v3-1 | 7.38 | 2.96 | 0.18 | 0.75 | 0.13 |  |
| P1-profile-native | train_batch-v3-1 | 16.13 | 3.33 | 0.19 | 0.76 | 0.13 |  |
| P2-profile-native-fused | forward_batch-v3-1 | 3.81 | 0.02 | 0.05 | 0.75 | 0.13 |  |
| P2-profile-native-fused | train_batch-v3-1 | 11.63 | 0.02 | 0.06 | 0.76 | 0.13 |  |
| P3-profile-rlk-round1 | forward_batch-v3-1 | 5.97 | 0.07 | 0.04 | 0.61 | 0.20 | 0.86 |
| P3-profile-rlk-round1 | train_batch-v3-1 | 14.62 | 0.07 | 0.04 | 0.61 | 0.20 | 2.16 |
| P4-profile-rlk-before | forward_batch-v3-1 | 9.89 | 1.29 | 1.97 | 0.60 | 0.26 | 0.86 |
| P4-profile-rlk-before | train_batch-v3-1 | 21.52 | 1.62 | 3.02 | 0.60 | 0.26 | 2.17 |

Fused-RoPE evidence (largest per-file line count = actor ranks seen; 4 expected):

- P2-profile-native-fused: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}
- S2-sync-native-fused: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}
- S2b-sync-native-fused-repeat: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}
- Y3-async-native-fused: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}

**A1:** A1 failed only the old rule that every process must have the same first PYTHONPATH entry. That rule was wrong for AReaL's rpc_server workers, which put their own dirs, none containing rl_engine, ahead of the tree. Runbook 5e2145b03 gates on where rl_engine actually resolves instead. A1 re-checked in place, no rerun, code and build unchanged.

- `runs/A1-pair-actor-head/check.json`: the new `rr_check.py`, verdict `TRUSTED`, `problems` empty. Per node: `pythonpath_heads` still 2 (the bundle's `AReaL/` and the tree), `rl_engine_roots` only the round1 tree, `rl_engine_tree_ids` `round1 25617bba1`.
  - `c_ext_mapped` and `c_ext_tree_ids` are empty and `cwd_rl_engine` is `{}` on both nodes: A1's snapshots were taken with the old `rr_env.sh`, which did not record the `maps` / `cwd` lines.
- `runs/A1-pair-actor-head/check-old-rule.json`: the old check (NOT_TRUSTED), kept as it was. `not-green-reason-old-rule.txt` is the one-line reason written when A1 was moved to `not-green/`.

**S1:** S1 first attempt: NOT_TRUSTED from a runbook bug. The snapshot filter did not track wrapper-launched actor ranks. Fixed in 75d229a58 and S1 re-run. Runs without --native-observe measure no mismatch count; their consistency now reads 'not measured' instead of 0 (A1/A2 re-checked, still TRUSTED). Kept as data only: first attempt S1 train_step 8.21 s, step 27.02 s, 796235 of 1262068 tokens differ (REPORT_ONLY).

- `not-green/S1-sync-native/`: the first attempt with its `check.json` and `REASON.txt`.
- `runs/A1-pair-actor-head/`, `runs/A2-pair-actor-worker/`: `check.json` from `75d229a58` (TRUSTED, `problems` empty; only `consistency` changed: `mismatch` and `same_mismatch` 0 -> null, `max_abs_diff` unchanged); the previous file is `check-before-consistency-fix.json`; A1 also keeps `check-old-rule.json`.
- The S1 re-run's node-a snapshots record the actor ranks (`orchestrators.areal.worker ... --role actor`, 4 per snapshot); its `check.json` has `snapshots.a.actor_pids` 12 and `snapshots.b.actor_pids` 0.

## Deviations
- The arm has no `rollout.log` at `run/native/`; the rollout logs are under `run/native/fileroot/**/` (copied with the other `*.log`).
- Left out as the runbook says: `rollout/*.jsonl`, `name_resolve/`, `*.lock`.
- Redaction fix: in the first push of this branch, the `PYTHONPATH=` lists of the rpc_server processes in `snap/node-a.txt` (72 lines) and `snap/node-b.txt` (35 lines) lost every entry before the first home-directory entry: the generic home-path rule let a path segment run across `:`. The rule now stops a segment at `:` `;` `,` `=`, and both files are regenerated from the raw snapshots with every entry kept, as placeholders.
