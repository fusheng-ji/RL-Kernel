## G6

| Arm | step | gen | old_log_prob | update_actor | update_weights |
|---|---:|---:|---:|---:|---:|
| R/R, #553 (ring CP) | 444.3 | 138.7 | 45.4 | 251.2 | 7.2 |
| R/R, FA4 deterministic (Ulysses CP) | 147.1 | 47.3 | 18.0 | 73.7 | 7.4 |
| P/P, stock verl-omni | 48.7 | 22.5 | 4.5 | 14.0 | 6.0 |

## Attention candidates

| Candidate | invariant | B200 fwd 14 h | B200 fwd+bwd 7 h | H100 fwd 14 h | H100 fwd+bwd 7 h | rel. L2 vs FP64 (B200) |
|---|---|---:|---:|---:|---:|---:|
| SDPA cuDNN | no | 0.14 | 0.62 | 0.30 | 0.66 | 2.34e-03 |
| FA4, default backward | no | 0.18 | 0.71 | 0.33 | 0.70 | 2.34e-03 |
| FA4, deterministic | yes | 0.18 | 0.72 | 0.28 | 0.73 | 2.34e-03 |
| SDPA flash | no | 0.46 | 0.99 | 0.47 | 0.94 | 2.28e-03 |
| FlexAttention | yes | 0.38 | 1.17 | 0.48 | 1.12 | 2.28e-03 |
| #576 h3_flash | yes | 0.62 | 1.86 | 0.67 | 1.31 | 1.66e-03 |
| SDPA mem-efficient | no | 0.94 | 2.18 | - | - | 2.28e-03 |
| #553 h3_full (today) | yes | 25.97 | 44.45 | 33.87 | 51.79 | 1.66e-03 |
