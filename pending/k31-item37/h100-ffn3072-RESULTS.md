# K3.1 item 37 make-up on H100, handoff `625921203abb90fa7e2a480f11487fd5f36c04d6` (`<RLK>` = `fc8baed2d9a9b329667e94f75cbbd7dd31bb3e55`, tree `2ef92e2c5`)

2 x 4 H100 (94 GB), node-a and node-b. FFN 3072 (the README default; no `--routed-ffn`, `"routed_ffn_override": null`), no OOM. Times CET, 2026-12-10 (UTC in `N*/times.txt`). `git status` before and after: `fc8baed2d… dirty=0`.

| task | strict cells / all bitwise | controls detected or rejected | cells with status `error` | largest `peak_gib_max_rank` | total seconds |
|---|---|---|---|---|---|
| N1 (world 4, 1 node) | 48 / True | 6 of 6 detected or rejected; rejected_layouts 15 of 15 `rejected` | 0 | 60.15 GiB | 129.5 s |
| N2 (world 8, 2 nodes) | 40 / True | 5 of 5 detected; rejected_layouts 15 of 15 `rejected` | 0 | 60.15 GiB | 93.6 s |

| stage | where | time | exit | result |
|---|---|---|---|---|
| N0 build + env + tests | node-a, 4 GPUs | 10:30–10:37 | srun 0, pytest 0 | 61 passed in 7.46 s; torch 2.13.0+cu130, Triton 3.7.1, `_C` inside `<RLK>` True |
| N1 | node-a, 4 GPUs | 10:37–10:39 | srun 0, torchrun 0 | `world 4 (1 nodes): strict cells 48, all bitwise: True` |
| N2 | node-a + node-b | 10:39–10:41 | srun 0, torchrun 0 on both, attempt 1 (no PXN retry) | `world 8 (2 nodes): strict cells 40, all bitwise: True` (node-a log) |
| N3 charts | node-a, CPU only | 10:41 | plot 0 | 3 PNGs |

Controls, N1 (all at the README's places):
- `nc_fault_bitflip` (tp2 pp2): drift at layer 2 `layers.2.self_attn.o_proj.weight_t`, owner logical rank 3;
- `nc_nccl_reduce` (TP4): drift at layer 0 `kda.o_proj_reduced` (NCCL reduce is not bitwise at TP4 here);
- `nc_pp_wire_flip` (pp2): drift at layer 2 `attn_res.attn_mix`, `pp_handoff_digests_equal` false;
- `nc_cp_kda_zero_init` (cp2): drift at layer 0 `kda.recurrence`;
- `nc_layout_disagree`: rejected, `layout_disagreement` (nothing ran);
- `nc_sp_fault_rs_row` (TP4 SP4): drift at layer 1 `kda.o_proj_reduced`, owner SP rank 3.

Controls, N2 (all at the README's places):
- fault (tp4 pp2): drift at layer 2 `o_proj.weight_t`, owner node 1, logical rank 7;
- NCCL reduce: TP8 across nodes, drift at layer 0 `kda.o_proj_reduced` (not bitwise);
- PP wire flip (tp4 pp2): drift at layer 2 `attn_res.attn_mix`, stage 1 on node 1, `pp_handoff_digests_equal` false;
- dropped KDA relay: CP4 round-robin, drift at layer 0 `kda.recurrence`, owner node 1;
- SP row fault: SP4 round-robin, drift at layer 1 `kda.o_proj_reduced`, owner node 1, SP rank 3.

N2 cells with groups across nodes (`info.inter_node`): TP 12, CP 7, EP 6, PP 16.

B200 reference (README): N1 peak 62.3 GiB per rank, 425 s; N2 peak 62.3 GiB, 309 s. H100: 60.15 GiB both; 129.5 s and 93.6 s.

Deviations: none in the commands. N2 launch environment (`N2/launch_env.txt`): `NCCL_SOCKET_IFNAME=<IFACE>`, `GLOO_SOCKET_IFNAME=<IFACE>`, `NCCL_RUNTIME_CONNECT=0` on both nodes, as the README's Rules; nothing else.

Files: `README-k31-37-makeup.md`; `N0/env.txt`, `N0/tests.txt`, `N0/gpus-before.txt`, `N0/build.log` (its last 50 lines); `N1/summary.json`, `N1/run.log`, `N1/gpus-before.txt`, `N1/reference/*.json`; `N2/summary.json`, `N2/run-node-a.log`, `N2/run-node-b.log` (renamed from the hostname-md5 names), `N2/gpus-before*.txt`, `N2/launch_env.txt`, `N2/attempts.txt` (N2 has no `reference/`, it reads N1's); `N3/plot.log`; `charts/*.png`; per stage `times.txt`, `status-before.txt`, `status-after.txt`. Not sent: `cells/`, `N1/reference/*.pt`, srun logs.
