# RFC #872 task 22 on H100: strict-path A/B (before vs after) against fused native — results

## Allocation

- 2 x 4 H100 (94 GB), the holder `<JOB_6>`: node-a (Ray head, actor) and node-b (rollout); exclusive, this account only;
  NumCPUs 176 (88 per node, every step `-c 88`).
- T22 in it from 2026-12-03T20:12:27Z (build) to 2026-12-03T22:34:57Z (tier E done), UTC.
- Tiers run: 0, B, D, C and the optional E (`rr_queue.sh <JOB_6>`, then `rr_queue.sh <JOB_6> E`), from a plain login
  shell in tmux. No NCCL variable set by us; nothing installed; no file changed.

## Step 0 findings

- `grep -n PYTHONPATH activate.sh start_ray.sh cluster_env.sh` in the bundle: no match (`grep exit=1`).
- The bundle's `rl_engine` resolves inside the bundle's own RL-Kernel copy (`step0/bundle-rl_engine.txt`, path
  redacted); `math-verify 0.8.0`.

## Build (`build/build-check.txt`)

          4 NVIDIA H100, 9.0
    torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
    ninja: yes
    after build seconds: 137
    before build seconds: 135
    after 8f6dc4e0f _C sha256 d58e245fad8f7e13 round1_fast_path True task22_python True task22_c_ext True
    before 75d229a58 _C sha256 75761633659b07e8 round1_fast_path True task22_python False task22_c_ext False
    BUILD OK

## GPU checks (last lines of `gpu-checks/gpu-checks.log`)

    [w4]     2097152 B  bitwise=True  one_shot      42.8 us  two_shot      46.1 us  nccl_all_reduce      28.8 us  nccl_rs_ag      53.8 us
    [w4]     4194304 B  bitwise=True  one_shot      62.7 us  two_shot      59.2 us  nccl_all_reduce      41.4 us  nccl_rs_ag     116.3 us
    [w4]    16777216 B  bitwise=True  one_shot     193.6 us  two_shot     166.1 us  nccl_all_reduce     105.6 us  nccl_rs_ag     140.0 us
    [w4]    67108864 B  bitwise=True  one_shot     709.0 us  two_shot     460.0 us  nccl_all_reduce     338.9 us  nccl_rs_ag     400.7 us
    [w4]   134217728 B  bitwise=True  one_shot    1394.1 us  two_shot     951.5 us  nccl_all_reduce     640.2 us  nccl_rs_ag     737.3 us
    gpu checks rc=0

## `python3 rr_table.py "$RR_OUT/runs"` (unchanged)

| run | verdict | arm | mode | fusion | actor node | steps | train_step | recompute_logp | step | rollout | update_weights | startup s | capture s | consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PA-profile-strict-after | TRUSTED | rlkernel | sync |  | head | 4 | 15.732 | 6.606 | 39.35 | 14.21 | 1.94 | 450 | 18 | PASS, 0 mismatch |
| PB-profile-strict-before | TRUSTED | rlkernel | sync |  | head | 4 | 14.795 | 6.356 | 38.15 | 14.17 | 1.95 | 454 | 19 | PASS, 0 mismatch |
| SA-sync-strict-after | TRUSTED | rlkernel | sync |  | head | 10 | 6.231 | 2.565 | 25.54 | 13.99 | 1.92 | 451 | 18 | PASS, 0 mismatch |
| SA2-sync-strict-after-repeat | TRUSTED | rlkernel | sync |  | head | 10 | 6.201 | 2.570 | 25.40 | 13.86 | 1.93 | 449 | 18 | PASS, 0 mismatch |
| SB-sync-strict-before | TRUSTED | rlkernel | sync |  | head | 10 | 6.952 | 2.829 | 26.14 | 13.60 | 1.94 | 580 | 19 | PASS, 0 mismatch |
| SB2-sync-strict-before-repeat | TRUSTED | rlkernel | sync |  | head | 10 | 6.866 | 2.841 | 26.47 | 14.00 | 1.90 | 452 | 19 | PASS, 0 mismatch |
| SN-sync-native-fused | TRUSTED | native | sync | fused | head | 10 | 5.391 | 2.270 | 21.68 | 11.25 | 1.92 | 432 | 7 | REPORT_ONLY, 775058 of 1262079 differ |
| YA-async-strict-after | TRUSTED | rlkernel | async |  | head | 10 | 6.217 | 2.697 | 22.65 | 5.92 | 6.78 | 450 | 17 | PASS, 0 same-mismatch |
| YB-async-strict-before | TRUSTED | rlkernel | async |  | head | 10 | 6.871 | 2.974 | 20.86 | 7.17 | 2.89 | 453 | 19 | PASS, 0 same-mismatch |
| YN-async-native-fused | TRUSTED | native | async | fused | head | 10 | 5.355 | 2.395 | 16.36 | 4.61 | 3.14 | 429 | 7 | REPORT_ONLY, 802517 of 1269303 differ |

Profiles (rank 0, actor version 3; GPU time of each range in seconds):

| run | call | device kernels | rope | attention | mlp | lm_head | det all_reduce |
|---|---|---:|---:|---:|---:|---:|---:|
| PA-profile-strict-after | forward_batch-v3-1 | 5.13 | 0.07 | 0.04 | 0.60 | 0.20 | 0.59 |
| PA-profile-strict-after | train_batch-v3-1 | 12.53 | 0.07 | 0.04 | 0.60 | 0.20 | 1.49 |
| PB-profile-strict-before | forward_batch-v3-1 | 5.96 | 0.07 | 0.04 | 0.60 | 0.20 | 0.87 |
| PB-profile-strict-before | train_batch-v3-1 | 14.61 | 0.07 | 0.04 | 0.60 | 0.20 | 2.18 |

Ratios of steady-state means (trusted runs only):

| pair | train_step | recompute_logp | step_seconds | rollout | update_weights |
|---|---|---:|---:|---:|---:|
| sync: after / before | 0.896x | 0.906x | 0.977x | 1.029x | 0.989x |
| sync: after / native fused | 1.156x | 1.130x | 1.178x | 1.244x | 0.998x |
| sync: before / native fused | 1.290x | 1.247x | 1.206x | 1.209x | 1.008x |
| async: after / before | 0.905x | 0.907x | 1.086x | 0.825x | 2.348x |
| async: after / native fused | 1.161x | 1.126x | 1.384x | 1.283x | 2.161x |
| async: before / native fused | 1.283x | 1.242x | 1.274x | 1.555x | 0.921x |
| sync repeat: after / before | 0.903x | 0.904x | 0.960x | 0.990x | 1.014x |

Fused-RoPE evidence (largest per-file line count = actor ranks seen; 4 expected):

- SN-sync-native-fused: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}
- YN-async-native-fused: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}

## Deviations

None. Every run of tiers B, D, C and E is TRUSTED with `driver_exit=0` and `check_exit=0`; `not-green/` is empty.
