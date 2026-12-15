# H100: RFC #954 row 23, GDN state lifecycle on the row 18-21 CUDA + Triton operators (2026-12-15)

One H100 (node-a, one GPU, 0 MiB in use at start), torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0, capability (9, 0).
`<RLK>` = `fbe39efddd8f2c43d4eafda09ab7cb13b1a77c1d` (handoff `38b26770b`), the handoff's `run.sh` unchanged,
`MAX_JOBS` default (32), step memory cap 256 GB. No rerun.

| Step | Result | Gate |
|---|---|---|
| S0 build + environment | `build rc=0`, capability (9, 0), all seven `_C` functions True, `tree-before.txt` and `tree-after.txt` empty | PASS |
| S1 state lifecycle (`test_gdn_state_lifecycle.py`) | 10 passed, 0 skipped, 0 failed, 0 errors (8.70 s) | PASS |
| S2 rest of `tests/ops/linear_attn` | 114 passed, 10 deselected, 0 skipped, 0 failed, 0 errors (28.51 s) | PASS |

**PASS.** No failure and no skip, so there is no failure line to quote. Same counts as the B200 dry run.
