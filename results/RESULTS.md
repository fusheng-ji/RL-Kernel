# K3.1 item 35 (SP) on H100, handoff `77a0bdf7071a0bdc98ecb94bb4b670a1fd4b880b` (`<RLK>` = `6666ec449b1b909dae742217dae33fcb2bb82812`)

2 x 4 H100 (94 GB), node-a and node-b; build with `KERNEL_ALIGN_DET_GEMM_SM90=1` only. Times CET, 2026-12-08 (UTC in `S*/times.txt`). `git status` before and after every stage: `6666ec449… dirty=0` (`S*/status-*.txt`).

| stage | where | time | exit | result |
|---|---|---|---|---|
| S0 build + env + tests | node-b, 4 GPUs | 17:35–17:42 | srun 0, pytest 0 | 42 passed; det GEMM `True` (`S0/env.txt`) |
| S1 `--preset node1x4` | node-b, 4 GPUs | 17:42–17:44 | srun 0, torchrun 0 | strict cells 78, all bitwise equal: True; 11 of 11 rejected layouts refused with their codes; no `--families core` rerun needed (no OOM) |
| S2 `--preset node2x4` | node-a + node-b | 17:55–17:57 | srun 0, torchrun 0 on both | strict cells 84, all bitwise equal: True; no SPLayoutError, no traceback |
| charts | node-a, CPU only | 17:57 | plot 0 | 3 PNGs |

Gate S1 (README, checked in `S1/matrix/summary.json`):
- `strict cells 78 all bitwise equal: True`.
- Negative controls: 28 control cells (7 kinds x SP2/SP4 x 2 fixtures; each SP2 cell runs as 2 DP replicas on the 4 GPUs, so `cells` has 42 control rows):
  - `nc_rs_rotated`: SP2 bitwise (both replicas, both fixtures), SP4 drifts (layer 0 `kda.o_proj_reduced`);
  - `nc_residual_fused`, `nc_norm_split`, `nc_rank_lse`, `nc_fault_rs_row`: drift at SP2 and SP4 for both fixtures;
  - `nc_fault_rs_row`: logp equal (0 mismatched tokens) and first drift layer 1 `kda.o_proj_reduced`, owner the last SP rank (SP2: 1, SP4: 3).
- Prior art, reported only: `pa_nccl_rs` and `pa_975_fp32_tree` bitwise at SP2, drift at SP4 (layer 0 `kda.o_proj_reduced`), as on B200.
- `unsupported_layouts`: 11 of 11 read `rejected <code>`.
- `sp_chain_tp1_vs_item31_tp1`: `bitwise_equal` true for both fixtures.
- `collective_check`: every `fixed_tree:*` entry true (TP2 6/6, TP4 6/6); for reference, at TP4 `nccl` 0/6, `rotated_tree` 0/6 and `fp32_tree_975` 3/6 (float32 only) are true; at TP2 all 24 true.
- `sp_cp_layout`: 9 of 9 entries `exact_cover: true`.
- No OOM in S1 (no `out of memory` in `S1/run.log`), so no `--families core` rerun.

Gate S2:
- `strict cells 84 all bitwise equal: True`: met.
- `sp_chain_tp1_vs_item31_tp1`: `bitwise_equal` true for both fixtures (0 mismatched tokens).
- PP2 x TP4-SP and EP PP2 x TP4-SP cells: `stage_nodes` `[[0], [1]]`; PP4 x TP2-SP: `[[0], [0], [1], [1]]`; `handoff_digests_equal` true for all 12 multi-stage cells.
- S2 also has `unsupported_layouts` 11 of 11 `rejected <code>`, `sp_cp_layout` 9 of 9 `exact_cover: true`, and `fixed_tree:*` 6 of 6 true (TP4); `nccl` 0/6 and `fp32_tree_975` 3/6 (float32 only) across the two nodes, reported only.
- TP4-SP DP replicas on node 1 equal the TP1 reference on node 0 (part of the strict set, all bitwise).

Deviation: S0 and S1 ran on node-b, not node-a as the README table says, so that they could run next to item 33 H0/H1 on node-a (same allocation, identical nodes).

Launch environment (S2, `S2/launch_env.txt`): `NCCL_SOCKET_IFNAME=<IFACE>`, `GLOO_SOCKET_IFNAME=<IFACE>`, `NCCL_RUNTIME_CONNECT=0` on both nodes, as the README gives; nothing else. S0/S1 ran with no NCCL variable.

Files: `README-k31-sp.md`; `S0/env.txt`, `S0/tests.txt`, `S0/tools.txt`, `S0/build.log` (its last 60 lines); `S1/matrix/summary.json`, `S1/run.log`; `S2/matrix/summary.json`, `S2/run.log` (node-a), `S2/run-node-b.log`, `S2/launch_env.txt`; `charts/*.png`, `charts/plot.log`; per stage `times.txt`, `status-before.txt`, `status-after.txt`. Torch deprecation lines keep their text with the site-packages prefix replaced by `<ENV>`. Not sent: `matrix/cells/*.pt` (208 files).
