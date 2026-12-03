# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 4 | 514983 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129496 | 0 | 0 | 0 | 129496 | 0 | 0 |
| 1 | 129210 | 0 | 0 | 0 | 129210 | 0 | 0 |
| 2 | 127631 | 0 | 0 | 0 | 127631 | 0 | 0 |
| 3 | 128646 | 0 | 0 | 0 | 128646 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 18s | 4 (1) | 450 | 620 | 14.21 | 15.73 | 6.61 | 39.35 | 2,262.3 | 3,652 |
