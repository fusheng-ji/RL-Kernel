# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 4 | 516365 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128944 | 0 | 0 | 0 | 128944 | 0 | 0 |
| 1 | 129434 | 0 | 0 | 0 | 129434 | 0 | 0 |
| 2 | 128665 | 0 | 0 | 0 | 128665 | 0 | 0 |
| 3 | 129322 | 0 | 0 | 0 | 129322 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 4 (1) | 454 | 620 | 14.17 | 14.79 | 6.36 | 38.15 | 2,280.1 | 3,955 |
