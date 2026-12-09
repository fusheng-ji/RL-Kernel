# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1268371 | 788730 | 3.08407 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129588 | 83053 | 0.742656 | 0.0114436 | 129588 | 83053 | 0 |
| 1 | 130343 | 83493 | 1.05769 | 0.0113927 | 130343 | 83493 | 0 |
| 2 | 128276 | 77710 | 0.742684 | 0.0104007 | 128276 | 77710 | 0 |
| 3 | 127545 | 83046 | 0.85499 | 0.0115294 | 127545 | 83046 | 0 |
| 4 | 127778 | 83722 | 0.759621 | 0.0119888 | 127778 | 83722 | 0 |
| 5 | 123392 | 75958 | 3.08407 | 0.0107076 | 123392 | 75958 | 0 |
| 6 | 127382 | 77494 | 0.891617 | 0.0104762 | 127382 | 77494 | 0 |
| 7 | 126039 | 77225 | 0.838686 | 0.0108494 | 126039 | 77225 | 0 |
| 8 | 125307 | 73723 | 0.834537 | 0.010114 | 125307 | 73723 | 0 |
| 9 | 122721 | 73306 | 0.718159 | 0.0103841 | 122721 | 73306 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 436 | 687 | 11.60 | 5.72 | 2.31 | 22.37 | 2,729.3 | 4,766 |
