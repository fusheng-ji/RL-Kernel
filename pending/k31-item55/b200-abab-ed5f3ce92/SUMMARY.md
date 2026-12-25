# Interleaved timing run (B200, 4 layers, 1 node, RL-Kernel `ed5f3ce92`)

Arms in run order: native-1, strict-1, native-2, strict-2, strict-readback. 196,608 tokens in every step.

| Phase | Native (s) | Strict (s) | Strict / native, pooled | Block 1 | Block 2 | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Rollout | 58.8 (56.7 to 62.6) | 66.5 (65.9 to 68.1) | 1.13 | 1.11 | 1.15 | slower |
| Train (with trainer logp) | 47.1 (46.3 to 48.2) | 50.2 (49.4 to 51.3) | 1.07 | 1.07 | 1.06 | slower |
| Trainer logp | 18.9 (18.3 to 19.9) | 19.7 (19.1 to 20.6) | 1.04 | 1.05 | 1.04 | no claim |
| Weight sync | 6.7 (6.3 to 7.2) | 6.7 (6.2 to 7.3) | 1.00 | 0.99 | 1.02 | no claim |
| E2E step | 131.0 (128.4 to 135.0) | 141.8 (140.4 to 143.4) | 1.08 | 1.07 | 1.09 | slower |

| Phase | Strict with readback / without | Result |
| --- | --- | --- |
| Rollout | 1.01 | no claim |
| Train (with trainer logp) | 1.01 | no claim |
| Trainer logp | 1.00 | no claim |
| Weight sync | 0.99 | no claim |
| E2E step | 1.00 | no claim |

| Arm | Window | Peak GPU (GiB) | Trainer | SGLang | Other | Unattributed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native-1 | step | 44.3 | 38.2 | 5.3 | 0.0 | 0.8 |
| native-1 | rollout | 27.6 | 8.3 | 18.5 | 0.0 | 0.8 |
| native-1 | train | 44.3 | 38.2 | 5.3 | 0.0 | 0.8 |
| strict-1 | step | 38.8 | 33.2 | 4.7 | 0.0 | 0.8 |
| strict-1 | rollout | 23.8 | 4.8 | 18.2 | 0.0 | 0.8 |
| strict-1 | train | 38.8 | 33.2 | 4.7 | 0.0 | 0.8 |
| native-2 | step | 44.6 | 38.5 | 5.3 | 0.0 | 0.8 |
| native-2 | rollout | 27.5 | 8.3 | 18.4 | 0.0 | 0.8 |
| native-2 | train | 44.6 | 38.5 | 5.3 | 0.0 | 0.8 |
| strict-2 | step | 38.8 | 33.2 | 4.7 | 0.0 | 0.8 |
| strict-2 | rollout | 23.8 | 4.8 | 18.2 | 0.0 | 0.8 |
| strict-2 | train | 38.8 | 33.2 | 4.7 | 0.0 | 0.8 |
| strict-readback | step | 38.4 | 32.9 | 4.7 | 0.0 | 0.8 |
| strict-readback | rollout | 23.9 | 4.8 | 18.3 | 0.0 | 0.8 |
| strict-readback | train | 38.4 | 32.9 | 4.7 | 0.0 | 0.8 |
