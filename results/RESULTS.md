# Kimi-K3.1 expert parallelism with the SM90 MXFP4 expert kernel: H100 results, round 2 (RFC #924 item 32)

Handoff `f93600b78` (`h100-handoff/k31-32-ep-20261208-r2/README.md`, copy in `README-k31-ep-r2.md`). `<RLK>` = new
detached worktree at `eeecece68` (PR #984 head), separate from the r1, item 31 and item 39 checkouts; clean before and
after every task (`status-*.txt`: `dirty=0`). Environment as r1: torch 2.13.0+cu130, CUDA 13.0, NCCL 2.29.7, Triton 3.7.1,
Python 3.12.15, H100 (SM 9.0). Node-local, run-unique Triton / Inductor caches under `/tmp/k31ep-r2-*` per task
(README "Compile caches"), removed afterwards. No NCCL variables in K0, K1, K3. Run 2026-12-08 16:29-16:35 CET; K0, K1
and K3 on node-b (4 GPUs) of the 2 x 4 holder, one task after the other. K2 (EP8, both nodes of the same holder) ran
17:15-17:16 CET, after item 31 T2/T3, and is added in a second commit.

Every result is reported as it came out; nothing was rerun. The `*_tables.pt` files are not pushed (README).

## Summary

| Task | EP | Experts | FFN | pass | prefill `timing.per_rank[0].wall_ms_median` | Did not pass |
|---|---|---|---|---|---|---|
| K0 | - | - | - | build ok; EP tests 33 passed, 1 skipped; kernel tests 16 passed | - | - |
| K1 | 2 | sm90mx | 3072 | **true** | 71.62 ms | - |
| K1 | 4 | sm90mx | 3072 | **true** | 36.61 ms | - |
| K3 | 4 | ref | 1024 | **true** | 71.92 ms | - |
| K2 | 8 | sm90mx | 3072 | **true** | 23.34 ms | - |

## K0: build and tests

**Expected:** `_C.__file__` inside `<RLK>`, `sm90_moe_bwd_dx` `True`; everything in `tests.txt` passes except
`test_sm90mx_experts_fail_closed_off_sm90` (skips on SM90); `test_sm90mx_ep1_layer_is_token_split_invariant` must pass,
not skip; `tests-sm90-kernel.txt` counts reported as they are.

**Result:** build exit 0 (`K0/build.log`, `KERNEL_ALIGN_MOE_SM90=1 MAX_JOBS=32`). `K0/env.txt`:
`2.13.0+cu130 NVIDIA H100 <RLK>/rl_engine/_C.cpython-312-x86_64-linux-gnu.so True 3.7.1`; `_C` is inside `<RLK>`
(`K0/checks.txt`). `K0/tests.txt`: **33 passed, 1 skipped**, `pytest exit=0`; the skip is
`test_sm90mx_experts_fail_closed_off_sm90` ("checks the fail-closed path off SM90"), and
`test_sm90mx_ep1_layer_is_token_split_invariant` **PASSED** (it failed on `out` in r1). `K0/tests-sm90-kernel.txt`
(`tests/test_sm90_fused_moe_mlp.py`, `tests/test_sm90_moe_backward.py`): **16 passed**, none skipped or failed.

## K1: EP2 and EP4 (`--experts sm90mx --ffn 3072 --tokens 2048`)

**Expected:** every case `"pass": true`; `vs_ep1` (out, logp, dx, ids, latent_combine_fp32), `run_to_run`,
`r3_replay_same_ep`, `r3_replay_ep_to_ep1` equal; `trace_vs_ep1.pass`; `r3_perturbed_replay.detected`; both
`combine_order_controls` detected (`bytes_changed` recorded, not required); all map controls pass.

**Result: both reports `pass` true** (`K1/ep2_report.json`, `K1/ep4_report.json`, each exit 0, `K1/runs.txt`). No
out-of-memory error, so no `--ffn 1536` rerun (r1: rank 0 ran out of memory in EP2).

| Report | Case | tokens | pass | everything above equal / detected / pass |
|---|---|---|---|---|
| EP2 | prefill / uneven / decode / one-rank / empty-first | 2048 / 103 / 2 / 128 / 32 | true (all five) | yes |
| EP4 | prefill / uneven / decode / one-rank / empty-first | 2048 / 82 / 4 / 128 / 96 | true (all five) | yes |

In the decode case of both reports one of the two `combine_order_controls` has `detected` true and `bytes_changed`
false (a 2- or 4-token batch can be bit-neutral under a reorder; README: recorded, not required); every other control
has `bytes_changed` true.

## K3: EP4 with the K3.1 reference experts (`--experts ref --ffn 1024 --tokens 2048`)

**Result: `pass` true** (`K3/ep4_report.json`, exit 0): all five cases (prefill 2048, uneven 82, decode 4, one-rank 128,
empty-first 96 tokens) equal to EP1 in out, logp, dx, ids and latent_combine_fp32; traces, replays and every control as
expected (both combine-order controls with `bytes_changed` true in every case).

## K2: EP8 over node-a and node-b (`--experts sm90mx --ffn 3072 --tokens 2048`)

**Expected:** as K1.

**Result: `pass` true** (`K2/ep8_report.json`, written by rank 0 on node-a), first attempt, exit 0 (`K2/attempts.txt`),
so no `NCCL_P2P_PXN_LEVEL=0` retry. NCCL as allowed by the README: the cluster's interface pin and
`NCCL_RUNTIME_CONNECT=0`, recorded in `K2/launch_env.txt` (interface names as `<IFACE>`). The two logs are renamed from
their md5 prefixes to `K2/ep8-node-a.log` and `K2/ep8-node-b.log` (README).

| Report | Case | tokens | pass | everything above equal / detected / pass |
|---|---|---|---|---|
| EP8 | prefill / uneven / decode / one-rank / empty-first | 2048 / 289 / 8 / 128 / 224 | true (all five) | yes |

All 13 local map controls and both collective map controls (`rank1_smaller_ep`, `rank1_corrupt_map`) pass. As in K1,
the decode case has `expert_id_asc_fp32` with `detected` true and `bytes_changed` false (an 8-token batch; recorded, not
required); every other combine-order control has `bytes_changed` true.

## Notes

- The `routing_digest_u64` values in the reports are the per-owner routing hashes and are kept as they are (README).
