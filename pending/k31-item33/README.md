# Kimi-K3.1 pipeline parallel (RFC #924 item 33) — B200 evidence

Evidence for `k31-pipeline-v1`. The matrix ran on the item-33 tree `103eeb66b`, using NVIDIA B200, torch 2.13.0+cu130 and NCCL 2.29.7, with TP = 1 per stage. All files are redacted: local paths are replaced by placeholders and host names are removed. The `.pt` tensor dumps are not included.

| Path | Content |
|---|---|
| `charts/` | consistency, timing, wire-size and footprint charts; `full93_stage_maps.json` (validated 93-layer PP2/4/8/16 maps) |
| `summary/single_node_13l`, `single_node_25l` | `ws2_k31_pp_compare.py` output: every one-node cell (and the negative controls) against PP1 |
| `summary/two_node_13l`, `two_node_25l` | the same for the two-node cells, against the one-node PP1 |
| `cells/<group>/<cell>/rank<R>.json` | per-rank report: stage map, wire, handoff digests, LoRA grad and sync digests, timings |
| `environment.json` | toolchain and device |

To regenerate: run `tools/validation/distributed/ws2_k31_pp_matrix.py` for each cell, then `ws2_k31_pp_compare.py --ref <pp1>`, then `ws2_k31_pp_plot.py`.
