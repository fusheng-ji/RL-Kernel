# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 3 | 386594 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128905 | 0 | 0 | 0 | 128905 | 0 | 0 |
| 1 | 129318 | 0 | 0 | 0 | 129318 | 0 | 0 |
| 2 | 128371 | 0 | 0 | 0 | 128371 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 43s | 3 (1) | 548 | 664 | 12.63 | 7.13 | 2.92 | 25.44 | 2,550.2 | 2,248 |
