# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1271494 | 299283 | 1.87802 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 508018 | 0 | 180037 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128578 | 0 | 0 | 0 | 128578 | 0 | 0 |
| 1 | 129117 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 129274 | 15064 | 0.596962 | 0.00281194 | 92542 | 0 | 0.284141 |
| 3 | 128693 | 65295 | 0.737801 | 0.0126006 | 0 | 0 | 1 |
| 4 | 128385 | 14141 | 1.82834 | 0.00273846 | 96030 | 0 | 0.252015 |
| 5 | 125761 | 62460 | 0.93401 | 0.0136404 | 0 | 0 | 1 |
| 6 | 126350 | 13348 | 0.716484 | 0.00285292 | 94027 | 0 | 0.255821 |
| 7 | 126357 | 57460 | 1.23725 | 0.0120388 | 0 | 0 | 1 |
| 8 | 124837 | 11172 | 0.884937 | 0.00251322 | 96841 | 0 | 0.22426 |
| 9 | 124142 | 60343 | 1.87802 | 0.0139743 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 18s | 10 (1) | 453 | 689 | - | 6.39 | 2.80 | 20.51 | - | 6,168 |
