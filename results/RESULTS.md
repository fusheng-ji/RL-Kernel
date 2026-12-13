# K3.1 item 37 on H100: multi-node matrix with the SM90 strict DSA and MXFP8 x MXFP4 experts (2026-12-13)

Handoff `900b8c150` (README `h100-handoff/k31-37-sm90-20261213/`), `<RLK>` = `2511ac3eaf3fc2ad5534a5fdd38dc8e45981eadb`, clean before
and after every task. One 2 x 4 H100 job; torch 2.13.0+cu130, CUDA 13.0, Triton 3.7.1. Flags `--dsa sm90_strict --experts sm90mx`,
default FFN 3072 (no `--routed-ffn`). Launch details: `launch.txt`.

| Task | Strict cells / all bitwise | Controls detected or rejected | Cells with status `error` | Largest `peak_gib_max_rank` | Total seconds |
|---|---|---|---|---|---|
| S0 | build (`KERNEL_ALIGN_DET_GEMM_SM90=1 KERNEL_ALIGN_MOE_SM90=1`) exit 0; capability (9, 0); `_C` inside `<RLK>`; `det_gemm_sm90 True`; `moe_sm90` devices `cuda:sm90`; 69 passed, 0 skipped | - | - | - | build + tests about 5 min |
| S1 (1 node, 4 ranks) | `world 4 (1 nodes): strict cells 34, all bitwise: True` | 6 of 6 (below); 15 of 15 layouts rejected | 0 | 22.57 | 48 |
| S2 (2 nodes, 2 x 4 ranks, `--reference S1`) | `world 8 (2 nodes): strict cells 28, all bitwise: True` | 5 of 5 (below); 15 of 15 layouts rejected | 0 | 22.57 | 42 |
| S3 | charts: `multinode-consistency.png`, `multinode-controls.png`, `multinode-latency.png` | - | - | - | - |

S1 not failed, so S1d was not run. S2 attempt 1 finished (no `NCCL_P2P_PXN_LEVEL=0` retry).

`summary.json` (S1 and S2): `kernel_profile` `{"dsa": "sm90_strict", "experts": "sm90mx"}`, `routed_ffn_override` null,
`manifest.kernels.dsa` starts with `rlk_k31_dsa_sm90_strict`, `manifest.kernels.routed_experts` with
`rlk_cuda_strict_p5_sm90_fused_mlp`.

**S1 controls** (first drift):

| Control | Layout | First drift |
|---|---|---|
| `nc_fault_bitflip` | TP2 x PP2 | layer 2 `layers.2.self_attn.o_proj.weight_t`, owner logical rank 3 |
| `nc_nccl_reduce` | TP4 | layer 0 `kda.o_proj_reduced` |
| `nc_pp_wire_flip` | PP2 | layer 2 `attn_res.attn_mix`, hand-off digests unequal |
| `nc_cp_kda_zero_init` | CP2 | layer 0 `kda.recurrence` |
| `nc_layout_disagree` | TP2 | rejected, `layout_disagreement` |
| `nc_dsa_oproj_bitflip` (new) | TP2 | layer 3 `moe.routed_latent_combine` (downstream of the replicated DSA output; same place as the B200 dry run) |

**S2 controls** (first drift):

| Control | Layout | First drift |
|---|---|---|
| `nc_fault_bitflip` | TP4 x PP2 | layer 2 `layers.2.self_attn.o_proj.weight_t`, node 1, logical rank 7 |
| `nc_nccl_reduce` | TP8 across nodes | layer 0 `kda.o_proj_reduced` |
| `nc_pp_wire_flip` | TP4 x PP2 | layer 2 `attn_res.attn_mix`, stage 1 on node 1, hand-off digests unequal |
| `nc_cp_kda_zero_init` | CP4 round-robin over nodes | layer 0 `kda.recurrence` |
| `nc_dsa_oproj_bitflip` (new) | TP8 | layer 3 `moe.routed_latent_combine` (the B200 dry run showed it first at layer 3 `moe_shared.situ_glu`) |

These bits are their own qualification: they are not compared with B200 or with the earlier H100 rounds.
