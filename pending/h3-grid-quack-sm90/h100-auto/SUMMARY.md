# H3 quack picked by `auto` on SM90, #1064's head, 1 x 4 H100 (2026-12-09)

One node (<CLUSTER> node-a), 4 x H100, one Slurm step per stage. `<RLK7>` = a new worktree at `f9ff5b920` (this handoff's
parent), built here; `RL_KERNEL_H3_BASE_GEMM` unset in every shell, `site-quack.env` not sourced, no quack plugin on
`PYTHONPATH`. Times CET; `times.txt` has them in UTC.

| Task | Time | Result |
|---|---|---|
| A0 checkout, strict build, backend | 23:39-23:43 | `commit.txt` `f9ff5b920`; `csrc-diff.txt` empty; build exit 0; `env.txt`: `0`, `_C` inside `<RLK7>`, `(9, 0)`, `((9, 0), (10, 0))`, `quack` |
| A1 base_gemm test, unmodified, no plugin | 23:43-23:44 | pytest exit 0: 14 passed, 0 skipped, 0 deselected (`test_settings` ran) |
| A2 TP4 forward profile, variable unset | 23:43-23:45 | exit 0; forward wall median 0.259 s on all 4 ranks (quack round Q2: Triton 0.345 s, quack 0.260 s); `quackgemm...Sm90` names in `report.json`: 8; `_det_gemm_fp32_kernel`: 0; peak 18.5 GiB per GPU |
| A3 H1, variable unset | 23:45-23:53 | engine and canonical exit 0, `pass` true in both; `calls/*` sha256 = G1 / H1r2 / Q3 (call0 `fb32878c2ac26cf3...`, call1 `5ad6ebcb4701ec98...`); `video_bitwise` / `audio_bitwise` true for both calls; peak 47,645 MiB per GPU (Q3 47,645); engine s: A alone 22.64, B alone 12.22, A+B 20.76 (Q3 quack 21.48 / 11.16 / 20.77; H1r2 Triton 24.77 / 16.83 / 31.28) |

## Notes

- A0's build ran with `CUDA_HOME` / `PATH` set to the CUDA 13 toolkit, as `<RLK6>`'s build, plus `PYTHONNOUSERSITE=1`; the
  README's build command is otherwise unchanged. `<RLK6>`'s build was not used.
- A3 used fresh node-local `TRITON_CACHE_DIR` and a new `VLLM_CACHE_ROOT` (`A3/A3-cache-env.txt`, which also records
  `RL_KERNEL_H3_BASE_GEMM count 0` inside the step).
- `A3/calls/` is not included; its sha256 are in `A3/A3-calls-sha256.txt`. No `.pt` in this folder.
- `<RLK7>` was clean before and after every stage (`*-status-*.txt`). No stage failed; there is no `not-green-attempts/`.
