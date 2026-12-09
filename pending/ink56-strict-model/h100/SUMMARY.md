# INK-56 strict model on H100, 12-09 (branch `handoff/h100-ink56-strict-results-20261208`)

Handoff `handoff/h100-ink56-strict-model-20261208` at `cc5d52233` (PR head `258306da1`), checked with `git ls-remote` before
the start; checkout clean before and after. Run 2026-12-09 16:45-16:59 CET on node-a of the 2 x 4 allocation (H100 94 GB,
SM90), inside the Miles image, one image step holding node-a's 4 GPUs (`--overlap`, nothing else on node-a), each stage pinned
to one GPU with `scripts/in_step.sh` (README way A): P0 card 0; then P1 card 3, P2 v1 card 0, P2 v2 card 1, P2 v3 card 2 in
parallel; then P3 v1-v3 card 0 and P3h (CPU). `TRITON_PTXAS_PATH` / `TRITON_PTXAS_BLACKWELL_PATH` set nowhere.

## TAG r3, and the r1 attempt in `not-green-attempts/`

**TAG is `r3`, not the README's `r1`**: `<WORK>/runs/` already held `P0-r1` ... `P3-v2-r1` from the 12-05 round on `76e34d98e`
and `P0-r2` ... `P3-v3-r2` from the 12-05 round on `3dfba9344`, and `in_step.sh` refuses to overwrite a stage folder. Every
README command was run with `TAG=r3`, including P3's `P2OUT=$WORK/runs/P2-<arith>-r3` and P3h's
`$WORK/runs/P2-<arith>-r3/export.json` -> `$WORK/runs/P3h-r3/`. Results folders here drop the TAG (`results/P0/` etc.).

The first attempt on 12-09 (03:50-03:54 UTC, node-b) ran with `TAG=r1`. P0, P1, P2 v1, P2 v2, P3 v1 and P3 v2 refused to
overwrite the 12-05 r1 folders (`in_step.sh` rc 2, "refusing to overwrite ... use a new TAG"), and our driver read the 12-05
P0 `stage.log` as P0's result and went on. Only P2 v3, P3 v3 and P3h v3 ran at `cc5d52233` (valid, kept for reference only);
P3h v1 / v2 compared the 12-05 exports with themselves. The error was ours (scheduler side), not the handoff's. That attempt
is in `not-green-attempts/` (per stage, `<stage>-r1/`, with `REASON.txt`; `step-r1/` has the step's status and log; the
12-05 folders themselves were not moved or changed). The r3 driver checks before counting a stage that its `stage.log`
starts after the step's start and says `tag=r3` and the `cc5d52233` tree, and stops on rc 2.

## Gates

Versions (`P0/env.txt`): `3.12.16 2.14.1+cu130 13.0 3.8.0 0.8.0 NVIDIA H100 (9, 0)`.

| stage | result |
|---|---|
| P0 | `CHECKPOINT_IDENTICAL` (`checkpoint.diff` empty), `config_matches_default True visits 48`, `gpu.txt` H100 cc 9.0: green |
| P1 | `pytest ARITH=v1 rc=0` (19 passed, 2 deselected, 341.56 s), `ARITH=v2 rc=0` (19 / 2, 154.19 s), `ARITH=v3 rc=0` (19 / 2, 135.91 s): green |
| P1 determinism (information) | `V2_V3_BACKWARD_DETERMINISTIC` (`2 passed, 19 deselected in 21.20s`) |
| P2 v1 / v2 / v3 | each 14 PASS, 0 FAIL, `ALL_PASS` (7 `bitwise.*`, `evidence.complete`, `evidence.fallback_free`, `logical_visits_48`, `kernel_arith=<arith>`, `export.routes_48x8`, `samples_4`, `strict_vs_trainer_mean_abs<=0.02`): green |
| P3h v1 / v2 / v3 | each 300 / 300 logprob bits equal, 0 visit hashes differing, no route visit differing, no partial visit differing |

P2 information (`gate.txt`, `report.json`):

| arith | strict vs trainer mean \|Δ\| (4 samples) | forward 300 tokens | forward packed 8 | decode | batch-8 decode | max_memory_gib |
|---|---|---|---|---|---|---|
| v1 | 0.01333 | 2.668 s | 4.763 s | 0.525 s/step | 1.201 s/step | 51.06 |
| v2 | 0.01170 | 0.594 s | 0.648 s | 0.224 s/step | 0.244 s/step | 50.08 |
| v3 | 0.01210 | 0.169 s | 0.179 s | 0.184 s/step | 0.203 s/step | 49.82 |

P3 (information only, H100 vs B200):

| arith | tokens | logprob bits equal | visit hashes differing | route visits differing | first partial visit differing |
|---|---|---|---|---|---|
| v1 | 300 | 79 | 47 | 47 (1-47) | 1 |
| v2 | 300 | 78 | 48 | 47 (1-47) | 0 |
| v3 | 300 | 90 | 48 | 47 (1-47) | 0 |

Same values as the 12-05 H100 round.

Times (CET): P0 16:45-16:46, P1 16:46-16:58, P2 v1 16:46-16:59, P2 v2 16:46-16:55, P2 v3 16:46-16:55, P3 and P3h 16:59.

## Deviations

- TAG `r3` instead of `r1` (above).
- One image step with `--overlap` (the allocation's other node was busy); nothing else ran on node-a during the step.
