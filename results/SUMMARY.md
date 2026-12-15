# H100: RFC #420 H3 PocketRL-style shared LoRA A/B on the H3 recipe, 2 x 4 H100 (2026-12-15)

Handoff `97667c9a6` (README `h100-handoff/h3-pocketrl-20261215/README.md`), steps unchanged.
`<RLKP>` = `5efdff8d34d0bb97533ff616cc6695c4b5d7cc04` (own detached worktree, not `<RLKR>`); `<VOP>` = verl-omni
`ec9ae700d2982c5fe1bf6a84df79dc7bc22e175e` on `d87ba139312c5cb509fcdd05cc91086f2b92433f` (`P0/`), on storage both nodes see.
`<H3W>` = the recipe round's workspace (venv, weights, data), nothing installed. torch 2.14.0+cu130, vLLM 0.33.0,
driver 580.178.04. One 2 x 4 allocation (node-a, node-b), the three arms back to back in the README's order
`ipc` -> `off` -> `ipc-trust`, each the README's `srun` (one `run.sh rr` task per node, whole node, `--gres=gpu:4`),
`RUN_TAG=p1-<mode>`, `+ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_LORA_SHARE=<mode>`, `NNODES=2`.
**NCCL / Gloo variables: none set** (the recipe R2/R3 rounds set none). `CUDA_HOME` = the CUDA 13.0 toolkit, as the
recipe round. Both checkouts clean before and after (`status-*.txt` empty). No rerun, no `not-green-attempts/`.

## One line per arm (medians of steps 2-8, s)

| arm | exit | R/R gate | step | gen | old_log_prob | update_actor | update_weights | peak MiB node-a / node-b |
|---|---|---|---:|---:|---:|---:|---:|---|
| `ipc` | 0 | PASS on every step (1-8) | 71.90 | 28.15 | 8.39 | 29.45 | **4.58** | 79,231 / 71,125 |
| `off` | 0 | PASS on every step (1-8) | 73.75 | 28.16 | 8.25 | 29.47 | **5.49** | 80,079 / 72,303 |
| `ipc-trust` | 0 | PASS on every step (1-8) | 70.48 | 28.48 | 8.09 | 27.27 | **3.93** | 70,793 / 78,569 |

Every arm: `run_info.txt` ends with `exit 0` and shows `verl-omni ec9ae700…` and `rl-kernel 5efdff8d3…`; `env.txt` says
`imports from the checkouts: True`; `summarize.py --brief` says `R/R gate PASS on every step` (steps 8). `train.log` has
9 `rlk_h3_sync_s mode=<mode> cp0` and 9 `cp1` lines (step 0 plus 8 steps). No bind refusal (`rlk_h3_share_lora refused`,
`RLKernelSyncError`, device-UUID mismatch): 0 lines in every arm.

**`update_weights` gap:** `off` 5.49 s; `ipc` 4.58 s (0.91 s faster); `ipc-trust` 3.93 s (1.56 s faster).
`off` against recipe R2 (72.3 s, `update_weights` 5.59 s, peak 79,999 MiB): 73.75 s, 5.49 s, 80,079 MiB.

## `rlk_h3_sync_s` medians over steps 2-8 (cp0 and cp1 together, 14 lines per arm, s)

| arm | export | rollout_load | resume_weights | resume_kv_cache | total |
|---|---:|---:|---:|---:|---:|
| `ipc` | 0.384 | 0.420 | 2.079 | 1.114 | 4.559 |
| `off` | 0.907 | 0.877 | 2.208 | 0.984 | 5.433 |
| `ipc-trust` | 0.000 | 0.006 | 2.262 | 1.181 | 3.907 |

Step 0 (the one-time bind): `ipc` `rollout_load` 28.84 s (cp0) / 28.61 s (cp1); `ipc-trust` 33.12 s / 30.48 s.

## Files

`P0/`: `git log` of `<RLKP>` (3) and `<VOP>` (2). `P1/<mode>/`: the README's files of each run folder (no `out/`,
no `lora-sync/`, no `.pt`, no `*.warn` was written). `outs/p1-<mode>.out`: the `srun` output of each arm.
`runner-tasks.txt`: start and end of each arm.
