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
