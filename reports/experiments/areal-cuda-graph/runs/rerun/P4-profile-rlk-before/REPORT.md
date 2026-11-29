# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 4 | 517270 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129596 | 0 | 0 | 0 | 129596 | 0 | 0 |
| 1 | 129459 | 0 | 0 | 0 | 129459 | 0 | 0 |
| 2 | 129574 | 0 | 0 | 0 | 129574 | 0 | 0 |
| 3 | 128641 | 0 | 0 | 0 | 128641 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 25s | 4 (1) | 493 | 840 | 14.37 | 57.82 | 20.50 | 95.52 | 2,251.6 | 3,886 |
