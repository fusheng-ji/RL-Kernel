# H100: RFC #923 QW4-14 + QW4-17 recheck on #919's head (2026-12-15)

One H100 (node-a, one GPU), torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0, driver 580.178.04. Trees T14 = `570543716`,
T17 = `0721451e7`, detached worktrees, `git status --porcelain --untracked-files=no` empty before and after (all four
`status-*.txt` files are empty). README commands unchanged, no rerun, no `not-green-attempts/`.

| Task | Tree | Result | Gate |
|---|---|---|---|
| R1 `tests/ops/linear_attn` | T14 | 110 passed, 1 skipped (vLLM 0.30.0-only agreement test) | PASS |
| R2 conv check, layers 0 1 2 4 5 6 8 9 10 | T14 | 9/9 exit 0, `gates.all` true 9/9 | PASS |
| R3 `tests/ops/linear_attn` | T17 | 130 passed, 1 skipped | PASS |
| R4 decode check, same 9 layers | T17 | 9/9 exit 0, `gates.all` true 9/9 | PASS |

**PASS** (all four hold). Same counts and gates as the B200 reference.

Not gated: the vLLM decode comparison in R4 is bitwise on all 9 layers, float32 and bfloat16 (64/64 steps output
and state bitwise, `out_max_abs_diff` 0, `final_state_rel_diff` 0), as in the earlier H100 round.
Times (UTC) in `times.txt`: the whole round took about 8 minutes.
