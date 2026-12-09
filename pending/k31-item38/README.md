# RFC #924 item 38: full-checkpoint WS2 closeout evidence (B200)

Checkpoint `moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Tokens: item 29's text fixture
(3 requests, BOS + 2304/416/128 tokens, 2848 targets, token digest `4ebdc6128a341cea`). All runs on NVIDIA B200,
torch 2.13.0+cu130, NCCL 2.29.7.

| file | what | code |
| --- | --- | --- |
| `reference_1gpu_summary.json` | one-GPU streamed TP1 reference, 2 repeats | e712366ea |
| `reference_1gpu_selected_logp.json` | the reference's 2848 selected logp (FP32), sha256 `9c8b86f3...` | e712366ea |
| `b200_2node_summary.json` | 2 x 8 GPUs: 8 strict cells + 1 bit-flip control | e712366ea |
| `b200_4node_summary.json` | 4 x 8 GPUs: 7 strict cells + 1 bit-flip control | e712366ea |
| `b200_per_layer_summary.json` | 1 x 4 GPUs: per-layer cells on layers 0/1/3/11/12/91/92, replayed from the reference's layer dumps | bf45770d7 |
| `anchor_vs_item29.json` | distance of the reference logp to item 29's S0_train logp (sha256 `bd4e99c7...`) | CPU comparison of the two FP32 logp tensors |

`reference_1gpu_summary.json` has an empty `git_sha` (the run used a snapshot without `.git`); its code is e712366ea.
The per-layer summary lists a bit-flip control on every layer; the control was injected on layer 1 only, so the
control rows of the other layers are clean TP2 runs (fixed in 9122957cc: the control now runs on its own layer only).

## Cells

| nodes | layout | placement | case | DP replicas | bitwise vs reference | ledger gates | peak GiB/GPU | first drift (controls) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 GPU | `tp1_pp1_cp1_ep1` (reference, streamed) | contiguous | strict | 2 repeats | 2/2 repeats equal | 5/5 | 105.81 | - |
| 2 | `tp8_pp2_cp1_ep8` | contiguous | strict | 1 | 1/1 | 5/5 | 103.02 | - |
| 2 | `tp1_pp2_cp1_ep8` | contiguous | strict | 8 | 8/8 | 5/5 | 145.74 | - |
| 2 | `tp2_pp1_cp1_ep16` | contiguous | strict | 8 | 8/8 | 5/5 | 147.55 | - |
| 2 | `tp4_pp1_cp2_ep16` | contiguous | strict | 2 | 2/2 | 5/5 | 124.32 | - |
| 2 | `tp2_pp2_cp2_ep8` | contiguous | strict | 2 | 2/2 | 5/5 | 122.2 | - |
| 2 | `tp8_pp2_cp1_ep8` | node_reversed | strict | 1 | 1/1 | 5/5 | 104.51 | - |
| 2 | `tp2_pp2_cp2_ep8` | shuffled | strict | 2 | 2/2 | 5/5 | 122.21 | - |
| 2 | `tp2_pp2_cp2_ep8` | round_robin_nodes | strict | 2 | 2/2 | 5/5 | 122.2 | - |
| 2 | `tp8_pp2_cp1_ep8` | contiguous | control: 1-bit `o_proj` | 1 | caught (1955 logp rows differ) | 5/5 | 104.51 | `layers.49.self_attn.o_proj.weight_t` (layer 49), owner PP1/TP7/node 1 |
| 4 | `tp1_pp1_cp1_ep32` | contiguous | strict | 32 | 32/32 | 5/5 | 149.99 | - |
| 4 | `tp2_pp1_cp4_ep32` | contiguous | strict | 4 | 4/4 | 5/5 | 101.78 | - |
| 4 | `tp8_pp4_cp1_ep8` | contiguous | strict | 1 | 1/1 | 5/5 | 55.88 | - |
| 4 | `tp4_pp2_cp2_ep16` | contiguous | strict | 2 | 2/2 | 5/5 | 66.78 | - |
| 4 | `tp8_pp2_cp2_ep16` | contiguous | strict | 1 | 1/1 | 5/5 | 60.78 | - |
| 4 | `tp8_pp4_cp1_ep8` | node_reversed | strict | 1 | 1/1 | 5/5 | 56.63 | - |
| 4 | `tp4_pp2_cp2_ep16` | shuffled | strict | 2 | 2/2 | 5/5 | 66.77 | - |
| 4 | `tp8_pp4_cp1_ep8` | contiguous | control: 1-bit `o_proj` | 1 | caught (2086 logp rows differ) | 5/5 | 56.63 | `layers.73.self_attn.o_proj.weight_t` (layer 73), owner PP3/TP7/node 3 |

Per-layer: 77/77 strict cells bitwise vs the node's TP1 cell; every replay equals the reference dump bit for bit
(layer 92 output and head logp included); the layer 1 control is caught at `layers.1.self_attn.o_proj.weight_t`,
owner TP1. Peak 24.51 GiB/GPU.
