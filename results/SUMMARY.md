# RFC #428 baseline C on H100: Qwen3-Next mitigation comparison, forward-only

Handoff `ac92781bc`; code `0ab022199` (bundle ref `local/qwen3-next-mitigation`, = fork `feat/qwen3-next-mitigation`); checkpoint `Qwen/Qwen3-Next-80B-A3B-Instruct` @ `9c7f2fbe8`.
One node, 4 x H100 (exclusive), `run.sh` as written with `CAP_HOURS=9.5`: `run.sh exit=0`, `ALL_DONE`. Details in `launch.txt`.

## Steps

| step | rc | duration |
|---|---:|---:|
| build | 0 | 1 min 33 s |
| chain | 0 | 85 min 20 s |
| fo-s0 | 0 | 10 min 27 s |
| fo-s3_r3 | 0 | 10 min 48 s |
| fo-s4_fp16 | 0 | 9 min 57 s |
| fo-strict | 0 | 62 min 29 s |

## Gates

| arm | rc | `trainer_exit` | `steps_completed` | `replays/` files | OOM / "CUDA driver error: file not found" in logs | largest `peak_reserved` (GiB) | arm-specific |
|---|---:|---:|---:|---:|---|---:|---|
| s0 | 0 | 0 | 8 | 8 | none | 42.76 |  |
| s3_r3 | 0 | 0 | 8 | 8 | none | 42.99 | `r3_routing_agreement` and `r3_no_replay_gap` in all 8 steps |
| s4_fp16 | 0 | 0 | 8 | 8 | none | 42.77 |  |
| strict | 0 | 0 | 8 | 8 | none | 39.52 | `bitwise_equal_fraction` 1.0 in all 8 steps |

All peaks are under 80 GiB. `replays/` counted on the node (not sent back).

## Comparison with B200

Mean |Δ logprob| is the mean of the 8 per-step means; p99 is the median over steps of the per-step p99; bitwise equal is over all tokens of the arm.

| arm | B200 mean \|Δ logprob\| | H100 mean \|Δ logprob\| | B200 p99 \|Δ\| (median over steps) | H100 p99 \|Δ\| (median over steps) | B200 tokens bitwise equal | H100 tokens bitwise equal | H100 tokens | H100 arm wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s0 | 0.0184 | 0.0182 | 0.246 | 0.246 | 34.5% | 34.1% | 143,740 | 10 min |
| s3_r3 | 0.0092 | 0.0090 | 0.134 | 0.133 | 38.3% | 38.2% | 144,885 | 11 min |
| s4_fp16 | 0.0086 | 0.0086 | 0.126 | 0.127 | 34.9% | 34.8% | 145,594 | 10 min |
| strict | 0.0000 | 0.0000 | 0.000 | 0.000 | 100.0% | 100.0% | 139,316 | 62 min |

## R3 routing (s3_r3, step-averaged)

| | B200 | H100 |
|---|---:|---:|
| tokens with an identical top-10 expert set | 74.7% | 75.6% |
| shared experts agreeing | 97.2% | 97.3% |
| mean \|Δ logprob\| without replay | 0.0177 | 0.0181 |
| mean \|Δ logprob\| with replay | 0.0092 | 0.0090 |

Per step (H100):

| step | identical top-10 set | shared experts | routed tokens | no-replay mean \|Δ\| | with-replay mean \|Δ\| |
|---:|---:|---:|---:|---:|---:|
| 0 | 75.0% | 97.3% | 1,191,216 | 0.0176 | 0.0095 |
| 1 | 76.2% | 97.4% | 1,075,056 | 0.0203 | 0.0101 |
| 2 | 75.6% | 97.3% | 946,848 | 0.0168 | 0.0080 |
| 3 | 75.2% | 97.3% | 934,944 | 0.0181 | 0.0086 |
| 4 | 75.9% | 97.4% | 927,072 | 0.0184 | 0.0091 |
| 5 | 75.2% | 97.3% | 1,052,880 | 0.0172 | 0.0087 |
| 6 | 75.1% | 97.2% | 957,216 | 0.0168 | 0.0082 |
| 7 | 76.4% | 97.4% | 1,018,176 | 0.0197 | 0.0099 |

B runs: `preflight`, `layers`, `l2` all `passed`, each with `source_commit` `0ab022199`.

Nothing in `not-green-attempts/`: no arm failed, nothing was rerun.
