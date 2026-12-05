# AReaL training-outcome report

Protocol areal-dense-v0 0.1.0 (proposal) (`protocol_v0.yaml`). Primary benchmark math500; final score = mean of the last 3 evaluations within the step budget; time-to-target = first of 3 consecutive evaluations at or above the target (censored if not confirmed); clock `launch_to_step_end_minus_eval_and_save` (start-up reported separately); GPU-hours = clock x all GPUs.

Held-out scores: `dapo_answer_line_math_verify_v1` (targets and margins); the strict `dapo_answer_line_v1` score is in `per_eval.csv` (`score_strict`).

† = run deviates from the protocol (smoke or calibration settings).

## pilot_a (async)

- target math500: n/a (no B0 step-0 or final-window score)
- target aime2024: n/a (no B0 step-0 or final-window score)

| Mode | Quality at fixed budget | Steps-to-target | Time-to-target | GPU-hours-to-target | Stability | Step time vs native |
|---|---|---:|---:|---:|---|---:|
| Native (async) | math500 n/a; aime2024 n/a; n=1 | n/a (0/1 reached) | n/a | n/a | 4 events, drawdown n/a, 1/1 failed | 1.00x |

Step time = steady-state mean per-update wall time (first update skipped, checkpoint and eval time removed); interval = 95 % bootstrap over updates.

## Runs

| run | arm | phase | mode | seed | status | steps | start-up s | final math500 | final aime2024 | final gsm8k | math500 steps / h to target | step s | lag0 | mean lag | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_a-B0-s1 | B0 | pilot_a | async | 1 | running | 112/300 | 263 | n/a | n/a | n/a | censored | 32.55 | 0.096 | 1.14 | 4 |

