# AReaL training-outcome report

Protocol areal-dense-v0 0.1.0 (proposal) (`protocol_v0.yaml`). Primary benchmark math500; final score = mean of the last 3 evaluations within the step budget; time-to-target = first of 3 consecutive evaluations at or above the target (censored if not confirmed); clock `launch_to_step_end_minus_eval_and_save` (start-up reported separately); GPU-hours = clock x all GPUs.

Held-out scores: `dapo_answer_line_math_verify_v1` (targets and margins); the strict `dapo_answer_line_v1` score is in `per_eval.csv` (`score_strict`).

† = run deviates from the protocol (smoke or calibration settings).

## pilot_a (async)

- target math500: 0.663 (s0 0.4240 + 0.8 x (B0 final 0.7233 - s0))
- target aime2024: 0.192 (s0 0.0250 + 0.8 x (B0 final 0.2337 - s0))

| Mode | Quality at fixed budget | Steps-to-target | Time-to-target | GPU-hours-to-target | Stability | Step time vs native |
|---|---|---:|---:|---:|---|---:|
| Native (async) | math500 0.723; aime2024 0.234; n=1 | 30 (1/1 reached) | 0.33 h | 2.7 | 10 events, drawdown 0.145, 0/1 failed | 1.00x |
| Strict (async) | math500 0.825 (within margin); aime2024 0.270 (within margin); n=1 | 30 (1/1 reached) | 0.45 h | 3.6 | 11 events, drawdown 0.112, 0/1 failed | 1.41x [1.34, 1.49] |

Pilot decision: **no_gain** []

Step time = steady-state mean per-update wall time (first update skipped, checkpoint and eval time removed); interval = 95 % bootstrap over updates.

## Runs

| run | arm | phase | mode | seed | status | steps | start-up s | final math500 | final aime2024 | final gsm8k | math500 steps / h to target | step s | lag0 | mean lag | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_a-B0-s1 | B0 | pilot_a | async | 1 | completed | 300/300 | 280 | 0.723 | 0.234 | 0.940 | 30 / 0.33 | 56.91 | 0.097 | 1.07 | 10 |
| pilot_a-B1-s1 | B1 | pilot_a | async | 1 | completed | 300/300 | 285 | 0.825 | 0.270 | 0.950 | 30 / 0.45 | 80.29 | 0.104 | 1.07 | 11 |

