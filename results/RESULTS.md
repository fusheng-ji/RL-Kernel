# Kimi-K3.1 expert parallelism with the SM90 MXFP4 expert kernel: H100 results (RFC #924 item 32)

Handoff `9ad9dc491` (`h100-handoff/k31-32-ep-20261206/README.md`, copy in `README-k31-ep.md`). `<RLK>` = detached
worktree at `67a062963` (`FETCH_HEAD~1`), clean before and after every stage (`status-*.txt`: `dirty=0`).
Environment: torch 2.13.0+cu130, CUDA 13.0, NCCL 2.29.7, Triton 3.7.1, Python 3.12.15, H100 (SM 9.0). Run 2026-12-08.
K0, K1 and K3 ran on node-a (4 GPUs); K2 ran on node-a + node-b (2 x 4 GPUs, one attempt).

Every result is reported as it came out; nothing was rerun except the README's FFN 1536 fallback after the K1 EP2
out-of-memory error. The `*_tables.pt` files are not pushed (README).

## Summary

| Task | EP | Experts | FFN | pass | prefill `timing.per_rank[0].wall_ms_median` | Did not pass |
|---|---|---|---|---|---|---|
| K0 | - | - | - | build ok; tests 1 failed, 30 passed, 1 skipped | - | `test_sm90mx_ep1_layer_is_token_split_invariant` |
| K1 | 2 | sm90mx | 3072 | no report (exit 1) | - | rank 0 out of memory in the decode case |
| K1 | 4 | sm90mx | 3072 | false | 37.96 ms | prefill, uneven, decode, empty-first |
| K1 (fallback) | 2 | sm90mx | 1536 | false | 58.31 ms | prefill, decode |
| K2 | 8 | sm90mx | 3072 | false | 24.03 ms | prefill, uneven, decode, empty-first |
| K3 | 4 | ref | 1024 | **true** | 73.56 ms | - |

The `kernel_ids.experts` field of every report reads `rlk_k31_ref_grouped_bf16_situ_v1`, also for the `sm90mx` runs:
the report writes a fixed kernel-id table. The expert backend in the table above is the `--experts` argument of each
run (`K1/runs.txt`, `K3/runs.txt`, README K2 command).

## K0: build and tests

**Expected:** `_C.__file__` inside `<RLK>`, `sm90_moe_bwd_dx` `True`; every test passes except
`test_sm90mx_experts_fail_closed_off_sm90` (skips on SM90); `test_sm90mx_ep1_layer_is_token_split_invariant` must pass;
`test_nccl_ep_matches_ep1` runs on 4 GPUs.

**Result:** build exit 0 (`K0/build.log`). `K0/env.txt`:
`2.13.0+cu130 NVIDIA H100 <RLK>/rl_engine/_C.cpython-312-x86_64-linux-gnu.so True 3.7.1` (the last field is the
Triton version, added to the README's command); `_C` is inside `<RLK>` (`K0/checks.txt`). Tests: **1 failed, 30 passed,
1 skipped** (`K0/tests.txt`). `test_sm90mx_experts_fail_closed_off_sm90` skipped as expected and
`test_nccl_ep_matches_ep1` passed, but `test_sm90mx_ep1_layer_is_token_split_invariant` **failed**.

- `tests/distributed/ep/test_k31_moe_ep.py::test_sm90mx_ep1_layer_is_token_split_invariant` (line 179), first error
  line: `E           AssertionError: out`. The EP1 `sm90mx` layer gives different `out` for 48 tokens in one call
  and the same tokens split 5 + 43.

## K1: EP2 and EP4 on node-a (`--experts sm90mx --ffn 3072 --tokens 2048`)

**Expected:** each report `"pass": true`, every `vs_ep1` (out, logp, dx, ids, latent_combine_fp32), `run_to_run`,
`r3_replay_same_ep`, `r3_replay_ep_to_ep1` equal; `trace_vs_ep1.pass`; perturbed replay and both combine-order
controls detected; all map controls pass.

**EP2, FFN 3072: did not finish** (`K1/ep2.log`, exit 1, no report). Prefill (`pass=False`) and uneven (`pass=True`)
ran; then rank 0 ran out of memory in the EP1 reference forward of the decode case
(`check_k31_moe_ep.py:329 ref.forward` -> `sm90_fused_mlp.py:143 sm90_moe_prepare_weight_ref`). The allocator first
failed to get 4932501504 bytes, then 2466250752 bytes. First error line (the exception):
`[rank0]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.30 GiB. GPU 0 has a total capacity of 93.09 GiB of which 597.31 MiB is free. Including non-PyTorch memory, this process has 92.49 GiB memory in use. Of the allocated memory 89.40 GiB is allocated by PyTorch, and 1.85 GiB is reserved by PyTorch but unallocated. ...`
Following the README, EP2 was rerun with `--ffn 1536` into `K1-ffn1536/`. EP4 at FFN 3072 did not run out of memory,
so it was not rerun.

**EP4, FFN 3072: `pass` false** (`K1/ep4_report.json`, exit 0).

| Case | tokens | pass | `vs_ep1` mismatched rows (out / logp / dx / latent) | first bad row | max abs diff out |
|---|---|---|---|---|---|
| prefill | 2048 | false | 3 / 3 / 3 / 3 | 511 | 4.742 |
| uneven | 82 | false | 16 / 16 / 16 / 16 | 1 | 9.5 |
| decode | 4 | false | 3 / 3 / 3 / 3 | 0 | 4.180 |
| one-rank | 128 | true | 0 | - | - |
| empty-first | 96 | false | 4 / 4 / 4 / 4 | 31 | 4.367 |

**EP2, FFN 1536 (fallback): `pass` false** (`K1-ffn1536/ep2_report.json`, exit 0).

| Case | tokens | pass | `vs_ep1` mismatched rows (out / logp / dx / latent) | first bad row | max abs diff out |
|---|---|---|---|---|---|
| prefill | 2048 | false | 1 / 1 / 1 / 1 | 1023 | 3.043 |
| uneven | 103 | true | 0 | - | - |
| decode | 2 | false | 1 / 1 / 1 / 1 | 0 | 3.227 |
| one-rank | 128 | true | 0 | - | - |
| empty-first | 32 | true | 0 | - | - |

In both reports, in every case: `ids` equal to EP1, `trace_vs_ep1.pass` true (same selected ids, owners, combine
sequence and owner row order), `run_to_run` and `r3_replay_same_ep` equal, `r3_perturbed_replay.detected` true, both
`combine_order_controls` detected, all `local_map_controls` and `collective_map_controls` pass. `r3_replay_ep_to_ep1` is
unequal exactly where `vs_ep1` is. First error lines (logs): EP4 `[ep4] prefill: pass=False wall=2090.8 ms`;
EP2 FFN 1536 `[ep2] prefill: pass=False wall=1404.7 ms`.

## K2: EP8 over node-a and node-b (`--experts sm90mx --ffn 3072 --tokens 2048`)

**Expected:** as K1. **Result: `pass` false** (`K2/ep8_report.json`, attempt 1, exit 0; logs `ep8-node-a.log`,
`ep8-node-b.log`; launch variables in `launch_env.txt`).

| Case | tokens | pass | `vs_ep1` mismatched rows (out / logp / dx / latent) | first bad row | max abs diff out |
|---|---|---|---|---|---|
| prefill | 2048 | false | 7 / 7 / 7 / 7 | 255 | 4.742 |
| uneven | 289 | false | 107 / 107 / 107 / 107 | 22 | 12.625 |
| decode | 8 | false | 7 / 7 / 7 / 7 | 0 | 4.438 |
| one-rank | 128 | true | 0 | - | - |
| empty-first | 224 | false | 10 / 10 / 10 / 10 | 31 | 8.859 |

Everything else as in K1 (ids equal, trace pass, run to run and same-EP replay equal, controls detected, map controls
pass). First error line: node-a `[ep8] prefill: pass=False wall=1945.7 ms`; node-b (ranks 4-7) has no error line (only
the launcher banner and PyTorch deprecation warnings), its processes exited 0.

## K3: EP4 with the K3.1 reference experts (`--experts ref --ffn 1024 --tokens 2048`)

**Expected:** as K1. **Result: `pass` true** (`K3/ep4_report.json`, exit 0): all five cases (prefill 2048, uneven 82,
decode 4, one-rank 128, empty-first 96 tokens) equal to EP1 in out, logp, dx, ids and latent_combine_fp32; traces,
replays and every control as expected.

## Notes

- With the `sm90mx` experts the routing and the EP traces equal EP1 in every case, while a few rows of `out` / `logp` /
  `dx` differ; with the reference experts (K3) everything is bitwise. This matches the K0 failure: the EP1 `sm90mx`
  layer is not token-split invariant on H100.
