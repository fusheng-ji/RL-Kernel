# H3 grid block binds the MM-RoPE row: B200 evidence (2026-11-29)

Code: `feat/h3-grid-rope-row` @ `6ff9e7b1f90e9249ce0f8afb5ca387f597dacf81`, base `test-h3` `e00224286`.
"Before" = the `test-h3` tree after the merge chain (chain tip `5986ccc7`, tree `d2f44c61`). verl-omni fork `e62c4bd`.
Hosts are `node-a`; paths are placeholders (`<E>`, `<E-G6>`, `<PROVIDER>`, `<FORK>`, `<TMP>`).

| Folder | What |
|---|---|
| `b200/g6-rr-this-pr/` | G6 R/R, 8 training steps, this PR: `gate-lines.txt` (one metrics line per step), `smi.csv`, `summary.txt` |
| `b200/g6-rr-before/` | the same on the chain tip |
| `b200/g6-pp/` | G6 P/P, stock verl-omni, the same day |
| `b200/g5/` | G5 TP4 x CP2 + SP, six rows (`report.json` each, `summary.txt`) |
| `b200/model/` | full model at 925 with LoRA: TP4 x CP2, TP8, PP2 x TP4; block inject at 40 |
| `b200/tests/this-pr/`, `b200/tests/base/` | GPU tests on 8 x B200, this PR and `e00224286` |

## G6, steps 2-8, median [range], seconds

| Arm | step | gen | old_log_prob | update_actor | update_weights | Peak MiB per GPU |
|---|---|---|---|---|---|---|
| R/R before | 446.3 [444.7-448.3] | 139.2 | 45.7 | 253.5 | 7.1 | 130,133 |
| R/R this PR | 444.3 [441.7-444.9] | 138.7 | 45.4 | 251.2 | 7.2 | 130,181 |
| P/P stock | 48.7 [45.2-56.8] | 22.5 | 4.5 | 14.0 | 6.0 | 66,913 |

Every step of both R/R runs: `rlk_mean_mismatch` 0 of 192, `rlk_train_mean_mismatch` 0 of 96,
`logprob_abs_diff_max` 0. Step 1 (before any update): `rollout_ppl`, `training_ppl` and all reward statistics equal
between the two R/R runs (forward unchanged); `grad_norm` 3.05e-4 vs 2.83e-4 (backward rounded once).

## Tests

This PR: 2967 passed, 3 failed, 82 skipped. Base: 2966 passed, the same 3 failed, 82 skipped.
