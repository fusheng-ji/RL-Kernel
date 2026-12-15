# H3 G7 mixed arms on 2 x 4 H100 (RFC #420)

Handoff `a7499550c` (scripts unchanged), `<RLK9>` = `a3c3cc5ff` (as built for S2r, the build check of each job run in place), `<VO4>` = verl-omni `f2e083c`; `site-g7.env` = `site-s2r.env` with `FORK_W=<VO4>` and node-local caches per job and TAG. 8 steps each, `TRAIN_TIMEOUT=4800`, step limit 90 min, G1 -> G4 on the same two nodes (node-a = Ray head / node 0, node-b = node 1), one exclusive allocation; both nodes clean with 4 idle GPUs before every task and after the last. No rerun was needed (no rc 96 / 97); nothing in `not-green-attempts/`.

| Task | Arm | Result | `logprob_abs_diff_max` step 1 / steps 2-8 | Median step (2-8) | gen | old_log_prob | update_actor | update_weights | Peak MiB node-a / node-b |
|---|---|---|---|---|---|---|---|---|---|
| G1 | R/P | exit 0, 8/8 steps; every step: 192 rollout digests compared, 96 / 96 velocity / mean mismatch; 96 training digests compared, 48 / 48 velocity / mean mismatch (expected) | 3.55e-05 / 8.57e-05 - 1.66e-04 | 72.65 s | 29.13 | 7.95 | 28.22 | 5.96 | 65,963 / 75,275 |
| G2 | P/R | exit 0, 8/8 steps; no digests (stock actor), not gated | 1.72e-05 / 1.00e-04 - 2.31e-04 | 71.46 s | 28.51 | 9.44 | 24.75 | 6.31 | 63,217 / 70,893 |
| G3 | P/P (same day) | exit 0, 8/8 steps; no digests (stock actor), not gated | 2.06e-05 / 3.92e-05 - 2.08e-04 | 72.87 s | 30.08 | 9.45 | 25.21 | 5.94 | 58,563 / 60,091 |
| G4 | R/R on `<VO4>` (same day) | exit 0, 8/8 steps, `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192 rollout and 96 training digests compared) | 0 / 0 - 0 | 71.20 s | 28.06 | 8.11 | 27.45 | 4.71 | 79,999 / 71,625 |

## Per step

**G1 (rp)**

| step | rollout digests | velocity mismatch | mean mismatch | train velocity mismatch | train mean mismatch | `logprob_abs_diff_max` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 192 | 96 | 96 | 48 | 48 | 3.55e-05 |
| 2 | 192 | 96 | 96 | 48 | 48 | 1.66e-04 |
| 3 | 192 | 96 | 96 | 48 | 48 | 1.52e-04 |
| 4 | 192 | 96 | 96 | 48 | 48 | 1.54e-04 |
| 5 | 192 | 96 | 96 | 48 | 48 | 1.37e-04 |
| 6 | 192 | 96 | 96 | 48 | 48 | 8.57e-05 |
| 7 | 192 | 96 | 96 | 48 | 48 | 1.51e-04 |
| 8 | 192 | 96 | 96 | 48 | 48 | 9.04e-05 |

**G2 (pr)**

| step | `logprob_abs_diff_max` |
|---:|---:|
| 1 | 1.72e-05 |
| 2 | 2.31e-04 |
| 3 | 1.09e-04 |
| 4 | 1.80e-04 |
| 5 | 1.37e-04 |
| 6 | 1.00e-04 |
| 7 | 2.07e-04 |
| 8 | 1.62e-04 |

**G3 (pp-sdpa)**

| step | `logprob_abs_diff_max` |
|---:|---:|
| 1 | 2.06e-05 |
| 2 | 2.08e-04 |
| 3 | 4.63e-05 |
| 4 | 1.57e-04 |
| 5 | 3.92e-05 |
| 6 | 9.16e-05 |
| 7 | 7.06e-05 |
| 8 | 1.41e-04 |

**G4 (rr-fast)**

| step | rollout digests | velocity mismatch | mean mismatch | train velocity mismatch | train mean mismatch | `logprob_abs_diff_max` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 192 | 0 | 0 | 0 | 0 | 0 |
| 2 | 192 | 0 | 0 | 0 | 0 | 0 |
| 3 | 192 | 0 | 0 | 0 | 0 | 0 |
| 4 | 192 | 0 | 0 | 0 | 0 | 0 |
| 5 | 192 | 0 | 0 | 0 | 0 | 0 |
| 6 | 192 | 0 | 0 | 0 | 0 | 0 |
| 7 | 192 | 0 | 0 | 0 | 0 | 0 |
| 8 | 192 | 0 | 0 | 0 | 0 | 0 |

Export paths (`lora-sync-listing.txt`): G1 has `job-<id>-rp/v000008/` (R/P), G2 has `job-<id>/v000008-step8/` with `cp0/` and `cp1/` (P/R into the binding). `sync-lines.txt` is empty in every task (the Ray logs carry no worker info lines). Trees clean after every task (`train_rc.txt`).
