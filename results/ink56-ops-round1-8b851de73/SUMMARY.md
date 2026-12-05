# INK-56 ops-kernels on H100, round 1 (handoff `06ef367db`, code `8b851de73`), TAG r1

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU.

| Stage | Verdict | Seconds |
|---|---|---|
| K0 | PASS | 3s |
| K1 | PASS | 1087s |
| K2 | PASS | 27s |
| K3 | PASS | 97s |
| K4 | PASS | 34s |
| K5 | PASS | 39s |

Versions (`K0/env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; code_head 8b851de73d8e4d4c4636fed1e0731803a4217695; code_tree 9185a4fb008bf55b2436a64a5065c3e4830d2569.

K3: informational_same_bits_as_b200 fwd 42 grad 15 of 42

K4 (`K4/bench.md`):

device NVIDIA H100, median ms

| op | tokens | ref fwd | native fwd | strict fwd | fwd speedup | ref fwd+bwd | strict fwd+bwd | fwd+bwd speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INK-08 attn_res_mix (5 src + addend) | 1 | 2.515 | 0.391 | 0.010 | 257.7x | 11.945 | 0.524 | 22.8x |
| INK-20 message_gate | 1 | 0.162 | - | 0.063 | 2.6x | 1.244 | 1.074 | 1.2x |
| INK-13 sink_gate | 1 | 0.026 | - | 0.007 | 3.9x | 0.430 | 0.301 | 1.4x |
| INK-11 relative_projection | 1 | 0.231 | 0.008 | 0.013 | 18.1x | 3.011 | 0.328 | 9.2x |
| INK-11 relative_projection exact=False | 1 | 0.233 | 0.008 | 0.006 | 40.2x | 3.017 | 0.334 | 9.0x |
| INK-07/12 q_l2_clip + tau | 1 | 0.181 | 0.035 | 0.006 | 29.7x | 1.572 | 0.280 | 5.6x |
| INK-07/12 rel_l2_clip + tau | 1 | 0.138 | 0.034 | 0.006 | 24.9x | 1.286 | 0.361 | 3.6x |
| INK-28 merge_expert_rows (weighted) | 1 | 0.336 | - | 0.006 | 56.1x | 1.957 | 0.201 | 9.8x |
| INK-28 update_block_residual | 1 | 0.022 | - | 0.005 | 4.4x | 0.310 | 0.199 | 1.6x |
| INK-08 attn_res_mix (5 src + addend) | 64 | 2.607 | 0.426 | 0.011 | 236.1x | 13.029 | 0.701 | 18.6x |
| INK-20 message_gate | 64 | 0.156 | - | 0.070 | 2.2x | 1.563 | 1.057 | 1.5x |
| INK-13 sink_gate | 64 | 0.032 | - | 0.008 | 4.2x | 0.562 | 0.331 | 1.7x |
| INK-11 relative_projection | 64 | 0.225 | 0.009 | 0.012 | 18.0x | 3.048 | 0.375 | 8.1x |
| INK-11 relative_projection exact=False | 64 | 0.230 | 0.009 | 0.006 | 36.2x | 3.030 | 0.371 | 8.2x |
| INK-07/12 q_l2_clip + tau | 64 | 0.180 | 0.039 | 0.006 | 28.8x | 1.482 | 0.377 | 3.9x |
| INK-07/12 rel_l2_clip + tau | 64 | 0.142 | 0.037 | 0.006 | 24.8x | 1.210 | 0.372 | 3.3x |
| INK-28 merge_expert_rows (weighted) | 64 | 0.376 | - | 0.008 | 49.2x | 2.191 | 0.224 | 9.8x |
| INK-28 update_block_residual | 64 | 0.025 | - | 0.006 | 4.4x | 0.245 | 0.148 | 1.7x |
| INK-08 attn_res_mix (5 src + addend) | 4096 | 2.593 | 1.575 | 0.099 | 26.1x | 12.297 | 0.556 | 22.1x |
| INK-20 message_gate | 4096 | 0.696 | - | 0.185 | 3.8x | 2.046 | 0.978 | 2.1x |
| INK-13 sink_gate | 4096 | 0.285 | - | 0.053 | 5.3x | 0.745 | 0.222 | 3.4x |
| INK-11 relative_projection | 4096 | 12.476 | 0.108 | 0.196 | 63.8x | 33.048 | 0.498 | 66.3x |
| INK-11 relative_projection exact=False | 4096 | 12.479 | 0.108 | 0.107 | 116.7x | 33.044 | 0.500 | 66.2x |
| INK-07/12 q_l2_clip + tau | 4096 | 0.472 | 0.368 | 0.030 | 15.6x | 1.738 | 0.302 | 5.8x |
| INK-07/12 rel_l2_clip + tau | 4096 | 0.141 | 0.070 | 0.011 | 13.2x | 1.220 | 0.377 | 3.2x |
| INK-28 merge_expert_rows (weighted) | 4096 | 1.424 | - | 0.095 | 15.0x | 5.294 | 0.269 | 19.7x |
| INK-28 update_block_residual | 4096 | 0.234 | - | 0.041 | 5.7x | 0.342 | 0.150 | 2.3x |
| INK-08 attn_res_mix (5 src + addend) | 16384 | 7.538 | 6.026 | 0.351 | 21.5x | 33.900 | 1.100 | 30.8x |
| INK-20 message_gate | 16384 | 2.759 | - | 0.641 | 4.3x | 7.876 | 2.764 | 2.8x |
| INK-13 sink_gate | 16384 | 1.043 | - | 0.196 | 5.3x | 2.772 | 0.476 | 5.8x |
| INK-11 relative_projection | 16384 | 49.452 | 0.404 | 0.717 | 68.9x | 128.667 | 1.742 | 73.9x |
| INK-11 relative_projection exact=False | 16384 | 49.450 | 0.404 | 0.473 | 104.6x | 128.697 | 1.503 | 85.6x |
| INK-07/12 q_l2_clip + tau | 16384 | 1.768 | 1.386 | 0.101 | 17.4x | 6.604 | 0.468 | 14.1x |
| INK-07/12 rel_l2_clip + tau | 16384 | 0.200 | 0.183 | 0.026 | 7.7x | 1.244 | 0.390 | 3.2x |
| INK-28 merge_expert_rows (weighted) | 16384 | 5.067 | - | 0.341 | 14.9x | 19.527 | 1.031 | 18.9x |
| INK-28 update_block_residual | 16384 | 0.922 | - | 0.146 | 6.3x | 1.375 | 0.598 | 2.3x |


K5 (`K5/o3.log`, last lines):
```
{"op": "message gate + RMSNorm -> bf16", "tokens": 64, "before_fwd_ms": 0.13926400244235992, "after_fwd_ms": 0.10444799810647964, "before_fwd_bwd_ms": 1.792799949645996, "after_fwd_bwd_ms": 1.0056000351905823, "fwd_speedup": 1.3333333808886128, "fwd_bwd_speedup": 1.7828161166543943}
{"op": "attn_res 1 query (5 src + addend)", "tokens": 4096, "before_fwd_ms": 0.13628800213336945, "after_fwd_ms": 0.09913600236177444, "before_fwd_bwd_ms": 0.8867679834365845, "after_fwd_bwd_ms": 0.8590880036354065, "fwd_speedup": 1.3747578970959224, "fwd_bwd_speedup": 1.0322201912773132}
{"op": "attn_res.input x3 (full layer)", "tokens": 4096, "before_fwd_ms": 0.3983840048313141, "after_fwd_ms": 0.23756800591945648, "before_fwd_bwd_ms": 2.2099039554595947, "after_fwd_bwd_ms": 1.2766720056533813, "fwd_speedup": 1.6769261638975899, "fwd_bwd_speedup": 1.7309880264262545}
{"op": "attn_res.message x4 (bank of 5)", "tokens": 4096, "before_fwd_ms": 0.4915199875831604, "after_fwd_ms": 0.24662399291992188, "before_fwd_bwd_ms": 2.7499520778656006, "after_fwd_bwd_ms": 1.4230720400810242, "fwd_speedup": 1.9929933895067362, "fwd_bwd_speedup": 1.9324053880708871}
{"op": "attn_res.input x3 + RMSNorm -> bf16", "tokens": 4096, "before_fwd_ms": 0.5440000295639038, "after_fwd_ms": 0.22617599368095398, "before_fwd_bwd_ms": 101.2649917602539, "after_fwd_bwd_ms": 1.4161280393600464, "fwd_speedup": 2.4052067627092, "fwd_bwd_speedup": 71.50835866933045}
{"op": "message gate + RMSNorm -> bf16", "tokens": 4096, "before_fwd_ms": 0.23692800104618073, "after_fwd_ms": 0.21590399742126465, "before_fwd_bwd_ms": 33.50979232788086, "after_fwd_bwd_ms": 1.123744010925293, "fwd_speedup": 1.0973766297800163, "fwd_bwd_speedup": 29.819773900542376}
{"op": "attn_res 1 query (5 src + addend)", "tokens": 16384, "before_fwd_ms": 0.49795201420783997, "after_fwd_ms": 0.3500800132751465, "before_fwd_bwd_ms": 1.3781760334968567, "after_fwd_bwd_ms": 1.1643199920654297, "fwd_speedup": 1.4223948678168983, "fwd_bwd_speedup": 1.18367462801361}
{"op": "attn_res.input x3 (full layer)", "tokens": 16384, "before_fwd_ms": 1.493984043598175, "after_fwd_ms": 0.9077119827270508, "before_fwd_bwd_ms": 5.37555193901062, "after_fwd_bwd_ms": 3.478208065032959, "fwd_speedup": 1.6458789484190564, "fwd_bwd_speedup": 1.5454946450880829}
{"op": "attn_res.message x4 (bank of 5)", "tokens": 16384, "before_fwd_ms": 1.8304959535598755, "after_fwd_ms": 0.9385600090026855, "before_fwd_bwd_ms": 6.792079925537109, "after_fwd_bwd_ms": 4.156928062438965, "fwd_speedup": 1.9503238322555012, "fwd_bwd_speedup": 1.6339180816980605}
{"op": "attn_res.input x3 + RMSNorm -> bf16", "tokens": 16384, "before_fwd_ms": 2.2212640047073364, "after_fwd_ms": 0.8529919981956482, "before_fwd_bwd_ms": 391.81756591796875, "after_fwd_bwd_ms": 4.476863861083984, "fwd_speedup": 2.604085395180755, "fwd_bwd_speedup": 87.52054520217148}
{"op": "message gate + RMSNorm -> bf16", "tokens": 16384, "before_fwd_ms": 0.8999679982662201, "after_fwd_ms": 0.7674880027770996, "before_fwd_bwd_ms": 131.15011596679688, "after_fwd_bwd_ms": 3.703679919242859, "fwd_speedup": 1.1726150702157574, "fwd_bwd_speedup": 35.410758712002256}
rc=0
```

Card 0 of node-a, 12-04 22:15-22:47 CET. Kept as its own folder (owner 2026-12-05); round 2 is `../ink56-ops-K0..K6`.
