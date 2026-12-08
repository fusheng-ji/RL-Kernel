# K3.1 item 37 (multinode) on H100, handoff `3b458fda83e17ef80dd78eed43186a88505a0496` (`<RLK>` = `dcf4b6634ec3998790eb46950889bdff2ea1e35d`)

2 x 4 H100 (94 GB), node-a and node-b. `--routed-ffn 1024` in M1 and M2 (no OOM). Times CET, 2026-12-08 (UTC in `M*/times.txt`). `git status` before and after every stage: `dcf4b6634… dirty=0`.

| task | strict cells / all bitwise | controls detected or rejected | cells with status `error` | largest `peak_gib_max_rank` | total seconds |
|---|---|---|---|---|---|
| M1 (world 4, 1 node) | 48 / True | 6 of 6 detected or rejected; rejected_layouts 15 of 15 `rejected` | 0 | 23.40 GiB | 73.9 s |
| M2 (world 8, 2 nodes) | 40 / True | 5 of 5 detected or rejected; rejected_layouts 15 of 15 `rejected` | 0 | 23.40 GiB | 58.4 s |

| stage | where | time | exit | result |
|---|---|---|---|---|
| M0 build + env + tests | node-b, 4 GPUs | 17:44–17:50 | srun 0, pytest 0 | 61 passed, none skipped |
| M1 | node-b, 4 GPUs | 17:50–17:52 | srun 0 | `world 4 (1 nodes): strict cells 48, all bitwise: True` |
| M2 | node-a + node-b | 17:57–17:58 | srun 0, torchrun 0 on both, attempt 1 (no PXN retry) | `world 8 (2 nodes): strict cells 40, all bitwise: True` (node-a log) |
| M3 charts | node-a, CPU only | 17:58 | plot 0 | 3 PNGs |

Controls, M1 (all as the README):
- `nc_fault_bitflip` (tp2 pp2): drift at layer 2 `layers.2.self_attn.o_proj.weight_t`, owner logical rank 3;
- `nc_nccl_reduce` (TP4): drift at layer 0 `kda.o_proj_reduced` (NCCL reduce is not bitwise at TP4 here);
- `nc_pp_wire_flip`: drift at layer 2 `attn_res.attn_mix`, `pp_handoff_digests_equal` false;
- `nc_cp_kda_zero_init`: drift at layer 0 `kda.recurrence`;
- `nc_layout_disagree`: rejected, `layout_disagreement` (nothing ran);
- `nc_sp_fault_rs_row`: drift at layer 1 `kda.o_proj_reduced`, owner SP rank 3.

Controls, M2 (all as the README):
- fault: drift at layer 2 `o_proj.weight_t`, owner node 1, logical rank 7;
- NCCL reduce: TP8 across nodes, drift at layer 0 `kda.o_proj_reduced` (not bitwise);
- PP wire flip: drift at layer 2 `attn_res.attn_mix`, stage 1 on node 1, `pp_handoff_digests_equal` false;
- dropped KDA relay: CP4 round-robin, drift at layer 0 `kda.recurrence` (owner node 1);
- SP row fault: SP4 round-robin, drift at layer 1 `kda.o_proj_reduced`, owner node 1, SP rank 3.

M2 cells with groups across nodes (`info.inter_node`): TP 12, CP 7, EP 6, PP 16.

Deviations: M0 and M1 ran on node-b (the node freed first by items 33/35; identical nodes). M2 launch environment (`M2/launch_env.txt`): `NCCL_SOCKET_IFNAME=<IFACE>`, `GLOO_SOCKET_IFNAME=<IFACE>`, `NCCL_RUNTIME_CONNECT=0` on both nodes, as for item 35; nothing else.

Files: `README-k31-37.md`; `M0/env.txt`, `M0/tests.txt`, `M0/tools.txt`, `M0/build.log` (its last 50 lines); `M1/summary.json`, `M1/run.log`, `M1/reference/*.json`; `M2/summary.json`, `M2/run-node-a.log`, `M2/run-node-b.log` (renamed from the md5 names), `M2/attempts.txt`, `M2/launch_env.txt` (M2 has no `reference/`, it reads M1's); `M3/plot.log`; `charts/*.png`; per stage `times.txt`, `status-before.txt`, `status-after.txt`. Not sent: `cells/`, `M1/reference/*.pt`.
