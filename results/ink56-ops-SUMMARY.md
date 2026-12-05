# INK-56 ops-kernels on H100, round 2 (handoff `8b540eaa3`, code `b9af22851`), TAG r2

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU.

| Stage | Verdict | Seconds |
|---|---|---|
| K0 | PASS | 4s |
| K1 | PASS | 1094s |
| K2 | PASS | 28s |
| K3 | PASS | 100s |
| K4 | PASS | 34s |
| K5 | PASS | 39s |
| K6 | PASS | 278s |

Versions (`K0/env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; code_head b9af22851596e945dd8ffbf6034a14f98d430e34; code_tree 5eef3af38da36f1912780c8dec1ca3dd8f670ac7.

K3: informational_same_bits_as_b200 fwd 42 grad 15 of 42

K4 (`K4/bench.md`):

device NVIDIA H100, median ms

| op | tokens | ref fwd | native fwd | strict fwd | fwd speedup | ref fwd+bwd | strict fwd+bwd | fwd+bwd speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INK-08 attn_res_mix (5 src + addend) | 1 | 2.680 | 0.402 | 0.010 | 265.1x | 15.134 | 0.682 | 22.2x |
| INK-20 message_gate | 1 | 0.169 | - | 0.065 | 2.6x | 1.347 | 1.314 | 1.0x |
| INK-13 sink_gate | 1 | 0.027 | - | 0.007 | 3.7x | 0.578 | 0.331 | 1.7x |
| INK-11 relative_projection | 1 | 0.248 | 0.009 | 0.013 | 19.1x | 3.334 | 0.545 | 6.1x |
| INK-11 relative_projection exact=False | 1 | 0.251 | 0.009 | 0.006 | 42.2x | 3.700 | 0.548 | 6.7x |
| INK-07/12 q_l2_clip + tau | 1 | 0.195 | 0.035 | 0.006 | 30.5x | 1.671 | 0.478 | 3.5x |
| INK-07/12 rel_l2_clip + tau | 1 | 0.150 | 0.034 | 0.006 | 25.2x | 1.612 | 0.477 | 3.4x |
| INK-28 merge_expert_rows (weighted) | 1 | 0.354 | - | 0.006 | 57.6x | 2.087 | 0.315 | 6.6x |
| INK-28 update_block_residual | 1 | 0.023 | - | 0.005 | 4.3x | 0.319 | 0.204 | 1.6x |
| INK-08 attn_res_mix (5 src + addend) | 64 | 2.744 | 0.434 | 0.011 | 243.6x | 13.766 | 0.701 | 19.6x |
| INK-20 message_gate | 64 | 0.169 | - | 0.069 | 2.5x | 1.573 | 1.047 | 1.5x |
| INK-13 sink_gate | 64 | 0.032 | - | 0.008 | 4.0x | 0.583 | 0.426 | 1.4x |
| INK-11 relative_projection | 64 | 0.244 | 0.010 | 0.013 | 19.0x | 3.285 | 0.483 | 6.8x |
| INK-11 relative_projection exact=False | 64 | 0.247 | 0.010 | 0.007 | 36.2x | 3.296 | 0.476 | 6.9x |
| INK-07/12 q_l2_clip + tau | 64 | 0.194 | 0.040 | 0.007 | 29.5x | 1.959 | 0.484 | 4.0x |
| INK-07/12 rel_l2_clip + tau | 64 | 0.152 | 0.037 | 0.006 | 25.2x | 1.382 | 0.480 | 2.9x |
| INK-28 merge_expert_rows (weighted) | 64 | 0.387 | - | 0.008 | 48.7x | 2.431 | 0.313 | 7.8x |
| INK-28 update_block_residual | 64 | 0.026 | - | 0.006 | 4.2x | 0.324 | 0.206 | 1.6x |
| INK-08 attn_res_mix (5 src + addend) | 4096 | 2.734 | 1.576 | 0.099 | 27.5x | 13.787 | 0.716 | 19.3x |
| INK-20 message_gate | 4096 | 0.699 | - | 0.185 | 3.8x | 2.053 | 1.421 | 1.4x |
| INK-13 sink_gate | 4096 | 0.287 | - | 0.054 | 5.3x | 0.747 | 0.336 | 2.2x |
| INK-11 relative_projection | 4096 | 12.483 | 0.109 | 0.196 | 63.8x | 33.079 | 0.604 | 54.8x |
| INK-11 relative_projection exact=False | 4096 | 12.484 | 0.109 | 0.107 | 116.6x | 33.064 | 0.586 | 56.4x |
| INK-07/12 q_l2_clip + tau | 4096 | 0.474 | 0.370 | 0.031 | 15.5x | 1.746 | 0.488 | 3.6x |
| INK-07/12 rel_l2_clip + tau | 4096 | 0.154 | 0.071 | 0.011 | 14.0x | 1.401 | 0.487 | 2.9x |
| INK-28 merge_expert_rows (weighted) | 4096 | 1.429 | - | 0.095 | 15.0x | 5.309 | 0.269 | 19.7x |
| INK-28 update_block_residual | 4096 | 0.235 | - | 0.042 | 5.6x | 0.342 | 0.202 | 1.7x |
| INK-08 attn_res_mix (5 src + addend) | 16384 | 7.552 | 6.028 | 0.351 | 21.5x | 33.957 | 1.103 | 30.8x |
| INK-20 message_gate | 16384 | 2.762 | - | 0.637 | 4.3x | 7.880 | 2.763 | 2.9x |
| INK-13 sink_gate | 16384 | 1.043 | - | 0.196 | 5.3x | 2.772 | 0.476 | 5.8x |
| INK-11 relative_projection | 16384 | 49.465 | 0.404 | 0.718 | 68.9x | 128.735 | 1.747 | 73.7x |
| INK-11 relative_projection exact=False | 16384 | 49.459 | 0.404 | 0.473 | 104.6x | 128.725 | 1.505 | 85.5x |
| INK-07/12 q_l2_clip + tau | 16384 | 1.772 | 1.386 | 0.102 | 17.4x | 6.605 | 0.468 | 14.1x |
| INK-07/12 rel_l2_clip + tau | 16384 | 0.202 | 0.185 | 0.026 | 7.8x | 1.401 | 0.480 | 2.9x |
| INK-28 merge_expert_rows (weighted) | 16384 | 5.065 | - | 0.341 | 14.8x | 19.536 | 1.031 | 18.9x |
| INK-28 update_block_residual | 16384 | 0.922 | - | 0.147 | 6.3x | 1.376 | 0.599 | 2.3x |


K5 (`K5/o3.log`, last lines):
```
{"op": "message gate + RMSNorm -> bf16", "tokens": 64, "before_fwd_ms": 0.14547200500965118, "after_fwd_ms": 0.10819199681282043, "before_fwd_bwd_ms": 3.0155200958251953, "after_fwd_bwd_ms": 1.3800959587097168, "fwd_speedup": 1.3445726975658627, "fwd_bwd_speedup": 2.185007554579374}
{"op": "attn_res 1 query (5 src + addend)", "tokens": 4096, "before_fwd_ms": 0.13606399297714233, "after_fwd_ms": 0.09935999661684036, "before_fwd_bwd_ms": 0.9043999910354614, "after_fwd_bwd_ms": 0.8628159761428833, "fwd_speedup": 1.3694041627421016, "fwd_bwd_speedup": 1.0481956941484494}
{"op": "attn_res.input x3 (full layer)", "tokens": 4096, "before_fwd_ms": 0.39743998646736145, "after_fwd_ms": 0.23641599714756012, "before_fwd_bwd_ms": 2.232432007789612, "after_fwd_bwd_ms": 1.2977439761161804, "fwd_speedup": 1.6811044568159974, "fwd_bwd_speedup": 1.7202407014600185}
{"op": "attn_res.message x4 (bank of 5)", "tokens": 4096, "before_fwd_ms": 0.4902079999446869, "after_fwd_ms": 0.2455040067434311, "before_fwd_bwd_ms": 2.7905280590057373, "after_fwd_bwd_ms": 1.454591989517212, "fwd_speedup": 1.996741342217639, "fwd_bwd_speedup": 1.9184266647391142}
{"op": "attn_res.input x3 + RMSNorm -> bf16", "tokens": 4096, "before_fwd_ms": 0.5439680218696594, "after_fwd_ms": 0.22518399357795715, "before_fwd_bwd_ms": 109.88009643554688, "after_fwd_bwd_ms": 1.4068479537963867, "fwd_speedup": 2.415660248432984, "fwd_bwd_speedup": 78.1037468470099}
{"op": "message gate + RMSNorm -> bf16", "tokens": 4096, "before_fwd_ms": 0.2367520034313202, "after_fwd_ms": 0.21347199380397797, "before_fwd_bwd_ms": 36.80468940734863, "after_fwd_bwd_ms": 1.4135839939117432, "fwd_speedup": 1.1090541630895117, "fwd_bwd_speedup": 26.03643615509594}
{"op": "attn_res 1 query (5 src + addend)", "tokens": 16384, "before_fwd_ms": 0.4989759922027588, "after_fwd_ms": 0.34992000460624695, "before_fwd_bwd_ms": 1.3814079761505127, "after_fwd_bwd_ms": 1.16593599319458, "fwd_speedup": 1.4259716096090005, "fwd_bwd_speedup": 1.1848060135492988}
{"op": "attn_res.input x3 (full layer)", "tokens": 16384, "before_fwd_ms": 1.4932000041007996, "after_fwd_ms": 0.9089599847793579, "before_fwd_bwd_ms": 5.394032001495361, "after_fwd_bwd_ms": 3.47161602973938, "fwd_speedup": 1.6427565889638813, "fwd_bwd_speedup": 1.553752475875133}
{"op": "attn_res.message x4 (bank of 5)", "tokens": 16384, "before_fwd_ms": 1.8314239978790283, "after_fwd_ms": 0.9395520091056824, "before_fwd_bwd_ms": 6.800175905227661, "after_fwd_bwd_ms": 4.5708160400390625, "fwd_speedup": 1.9492523885104338, "fwd_bwd_speedup": 1.4877378231064287}
{"op": "attn_res.input x3 + RMSNorm -> bf16", "tokens": 16384, "before_fwd_ms": 2.221119999885559, "after_fwd_ms": 0.8535360097885132, "before_fwd_bwd_ms": 422.5554504394531, "after_fwd_bwd_ms": 4.470111846923828, "fwd_speedup": 2.6022569339938006, "fwd_bwd_speedup": 94.52905540389123}
{"op": "message gate + RMSNorm -> bf16", "tokens": 16384, "before_fwd_ms": 0.8996320068836212, "after_fwd_ms": 0.7653120160102844, "before_fwd_bwd_ms": 142.55935668945312, "after_fwd_bwd_ms": 3.701807975769043, "fwd_speedup": 1.175510103151878, "fwd_bwd_speedup": 38.51073789418715}
rc=0
```

K6: `pytest.txt` last line `rc=0`; `ptxas.txt`:
```
bundled Build cuda_12.9.r12.9/compiler.36037853_0
alt Build cuda_13.0.r13.0/compiler.36424714_0
```

Card 3 of node-a, 12-05 03:43-04:09 CET (the first card freed by strict-model P2). Round 1 (code `8b851de73`, K0-K5 all PASS) is in `ink56-ops-round1-8b851de73/`.
