# AReaL training-outcome report

Protocol areal-dense-v0-smoke 0.1.0 (proposal) (`smoke_protocol.yaml`). Primary benchmark math500; final score = mean of the last 3 evaluations within the step budget; time-to-target = first of 3 consecutive evaluations at or above the target (censored if not confirmed); clock `launch_to_step_end_minus_eval_and_save` (start-up reported separately); GPU-hours = clock x all GPUs.

Held-out scores: `dapo_answer_line_math_verify_v1` (targets and margins); the strict `dapo_answer_line_v1` score is in `per_eval.csv` (`score_strict`).

† = run deviates from the protocol (smoke or calibration settings).

## pilot_a (async)

- target math500: n/a (uninformative: B0 gain 0.0107 is below the minimum 0.0500)
- target aime2024: n/a (uninformative: B0 gain 0.0111 is below the minimum 0.0330)

| Mode | Quality at fixed budget | Steps-to-target | Time-to-target | GPU-hours-to-target | Stability | Step time vs native |
|---|---|---:|---:|---:|---|---:|
| Native (async) † | math500 0.483; aime2024 0.011; n=1 | n/a (0/1 reached) | n/a | n/a | 0 events, drawdown 0.000, 0/1 failed | 1.00x |
| Strict (async) † | math500 0.487 (within margin); aime2024 0.000 (within margin); n=1 | n/a (0/1 reached) | n/a | n/a | 0 events, drawdown 0.050, 0/1 failed | 1.23x [0.84, 1.73] |

Pilot decision: **no_gain** []

Step time = steady-state mean per-update wall time (first update skipped, checkpoint and eval time removed); interval = 95 % bootstrap over updates.

## Runs

| run | arm | phase | mode | seed | status | steps | start-up s | final math500 | final aime2024 | final gsm8k | math500 steps / h to target | step s | lag0 | mean lag | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0-smoke-B0 † | B0 | pilot_a | async | 1 | completed | 3/3 | 296 | 0.483 | 0.011 | 0.723 | censored | 7.30 | 0.312 | 0.69 | 0 |
| S1-smoke-B1 † | B1 | pilot_a | async | 1 | completed | 3/3 | 296 | 0.487 | 0.000 | 0.716 | censored | 8.96 | 0.364 | 0.64 | 0 |

