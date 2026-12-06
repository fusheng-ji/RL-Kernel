| Family | Tasks | observe TP1 | partial TP1 | partial+GDN TP1 | strict TP1 | strict+GDN TP1 | observe TP2 | partial+GDN TP2 | strict+GDN TP2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `embedding` | 9 | native | native | native | refused | refused | native | native | refused |
| `residual_norm` | 10 | native | native | native | refused | refused | native | native | refused |
| `projection` | 12 | native | native | native | refused | refused | native | native | refused |
| `gdn_conv` | 21 | native | native | RL-Kernel | refused | RL-Kernel | native | RL-Kernel | RL-Kernel |
| `gdn_gating` | 22 | native | native | RL-Kernel | refused | RL-Kernel | native | RL-Kernel | RL-Kernel |
| `gdn_recurrence` | 23, 24 | native | native | RL-Kernel | refused | RL-Kernel | native | RL-Kernel | RL-Kernel |
| `gdn_state` | 26 | native | native | RL-Kernel | refused | RL-Kernel | native | RL-Kernel | RL-Kernel |
| `gdn_output_norm` | 10, 22 | native | native | native | refused | refused | native | native | refused |
| `qk_norm` | 10 | native | native | native | refused | refused | native | native | refused |
| `rope` | 11 | native | RL-Kernel | RL-Kernel | RL-Kernel | RL-Kernel | native | RL-Kernel | RL-Kernel |
| `full_attention` | 15, 16 | native | native | native | refused | refused | native | native | refused |
| `attention_gate` | 14 | native | native | native | refused | refused | native | native | refused |
| `router` | 12, 29 | native | native | native | refused | refused | native | native | refused |
| `experts` | 14, 30, 31, 32 | native | native | native | refused | refused | native | native | refused |
| `shared_expert` | 14, 31, 33 | native | native | native | refused | refused | native | native | refused |
| `moe_combine` | 33, 34 | native | native | native | refused | refused | native | native | refused |
| `tp_reduction` | 38 | - | - | - | - | - | native | native | refused |
| `lm_head` | 17 | native | native | native | refused | refused | native | native | refused |
| `target_logprob` | 18 | RL-Kernel | RL-Kernel | RL-Kernel | RL-Kernel | RL-Kernel | RL-Kernel | RL-Kernel | RL-Kernel |
