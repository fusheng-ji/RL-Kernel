# H100: RFC #420 H3 PocketRL shared base DiT (CUDA IPC) on the H3 recipe, 2 x 4 H100 (2026-12-16)

Handoff `handoff/h100-h3-pocketrl-base-20261215` (README `h100-handoff/h3-pocketrl-base-20261215/README.md`), steps
unchanged. `<RLKB>` = `fb0d20cac0483a97675f7f5c99c081d34cd827dd` (own detached worktree); `<VOB>` = verl-omni
`1be718c875d6e17d054324599f034af51314b291` (`Q0/`), on storage both nodes see. `<H3W>` = the recipe round's workspace
(venv, weights, data), nothing installed. torch 2.14.0+cu130, vLLM 0.33.0, driver 580.178.04. One 2 x 4 allocation
(node-a, node-b), the three arms back to back in the README's order `ipc-trust:ipc` -> `ipc-trust:off` -> `off:off`,
each the README's `srun` (one `run.sh awake` task per node, whole node), `RUN_TAG=q1-<mode>-base<base>`, `NNODES=2`.
**NCCL / Gloo variables: none set** (the recipe R2/R3 rounds set none). `CUDA_HOME` = the CUDA 13.0 toolkit, as the
recipe round. Both checkouts clean before and after (`status-*.txt` empty). No rerun, no `not-green-attempts/`.

## One line per arm (medians of steps 2-8, s)

| arm (`mode`, `base`) | exit | R/R gate | step | gen | old_log_prob | update_actor | update_weights | peak MiB node-a / node-b |
|---|---|---|---:|---:|---:|---:|---:|---|
| `ipc-trust`, `ipc` | 0 | PASS on every step (1-8) | 62.89 | 25.07 | 7.90 | 27.47 | 0.27 | **56,261 / 61,257** |
| `ipc-trust`, `off` | 0 | PASS on every step (1-8) | 63.15 | 25.30 | 8.12 | 27.69 | 0.28 | 78,823 / 71,047 |
| `off`, `off` | 0 | PASS on every step (1-8) | 65.31 | 25.60 | 7.83 | 28.34 | 2.16 | 79,703 / 71,847 |

Every arm: `run_info.txt` ends with `exit 0` and shows `rl-kernel fb0d20cac…` and `verl-omni 1be718c87…`; `env.txt`
says `imports from the checkouts: True`; `summarize.py --brief` says `R/R gate PASS on every step` (steps 8).
`train.log` has 9 `rlk_h3_sync_s mode=<mode> cp0` and 9 `cp1` lines (step 0 plus 8 steps); the first arm's read
`mode=ipc-trust+base`. Bind refusal / OOM lines (`shared base checksum`, `is not this worker`, `rlk_h3_install failed`,
`rlk_h3_share_lora refused`, `RLKernelSyncError`, out of memory): 0 in every arm. No `*.warn` files.

**Peak:** the shared-base arm's highest node (61,257 MiB) is 17,566 MiB below `ipc-trust`/`off` (78,823) and 18,446
below `off`/`off` (79,703) (B200: 62,816 vs 80,382 and 81,792 MiB).

## `rlk_h3_sync_s` medians over steps 2-8 (cp0 and cp1 together, 14 lines per arm, s)

| arm | export | rollout_load | total |
|---|---:|---:|---:|
| `ipc-trust`, `ipc` | 0.000 | 0.007 | 0.260 |
| `ipc-trust`, `off` | 0.000 | 0.007 | 0.271 |
| `off`, `off` | 0.934 | 0.807 | 2.110 |

(These lines carry `export`, `rollout_load`, `offload_actor_to_cpu` and `total`; regex
`rlk_h3_sync_s mode=(\S+) (cp[01]) v\d+-step(\d+) export=([\d.]+) rollout_load=([\d.]+)`, steps 2-8.)

First arm's step-0 sync lines (the one-time bind):

```
rlk_h3_sync_s mode=ipc-trust+base cp0 v000000-step0 export=0.549 rollout_load=6.057 offload_actor_to_cpu=0.118 total=6.948
rlk_h3_sync_s mode=ipc-trust+base cp1 v000000-step0 export=0.504 rollout_load=6.216 offload_actor_to_cpu=0.120 total=6.954
```

Step-0 `rollout_load` of the other arms: `ipc-trust`/`off` 30.10 s (cp0) / 32.28 s (cp1); `off`/`off` 29.59 / 32.90 s.

## Files

- `Q0/`: `rlkb-log.txt`, `vob-log.txt` (the two `log` outputs).
- `Q1/<mode>-base<base>/`: the run folder without `out/`, `lora-sync/` and every `.pt`.
- `outs/q1-<mode>-base<base>.out`: the `srun` output of each arm.
- `runner-tasks.txt`: start / end lines of the runner; `status-{before,after}-*.txt`: checkout status (empty).
