# H100 handoff: H3 Phase 3 training curves on 2 x 4 H100 (2026-12-17)

## Why

RFC #420. The question is whether a bitwise-consistent rollout (R/R) trains better than the stock rollout (P/P).

On B200 (3 seeds x 100 steps per arm), with `algorithm.rollout_correction.bypass_mode=True` (the rollout log-prob is
the old log-prob, no recompute pass), flow-GRPO clip 1e-5 and one mini-batch per step:

| Arm | Validation reward at step 100, mean (seeds 42 / 43 / 44) | Mean s/step |
|---|---|---|
| R/R + bypass | 0.559 (0.563 / 0.543 / 0.570) | 284 |
| P/P + recompute | 0.549 (0.541 / 0.563 / 0.544) | 299 |
| P/P + bypass | 0.484 (0.481 / 0.488 / 0.483), about 49 % of samples clipped | 263 |

The H100 bypass diagnostic (`handoff/h100-h3-bypass-diag-results-20261214`) showed the same per-step mismatch and
clipping on H100 as on B200 (P/P clips 21-72 % at 1e-5, R/R ratio exactly 1), but only for 8 steps. This round runs
the same 100-step curves on H100.

**Code:** `<RLKR>` = this README's parent commit, `32a6ded5e`: the head of #1090 as merged, and the same commit as
the bypass diagnostic. verl-omni stays at the pinned fork commit `d87ba13`.

**Environment:** reuse the recipe round's workspace `<H3W>` (host venv, weights, reward models) and the av2k prompt
set the bypass diagnostic built in its B0 (`<H3W>/data/av2k`). Nothing is installed or rebuilt.

## Arms and order

Every arm: 2 x 4 H100 exclusive, 100 steps, 16 prompts x 8 samples, one mini-batch per step, lr 1e-4, clip 1e-5,
validation on the 64 av2k test prompts before step 1 and every 10 steps.

| Priority | Arm | Variant | Mode | Seed | Est. time |
|---|---|---|---|---|---|
| 1 | **a1** | `rr` | bypass | 42 | ~13.5 h |
| 1 | **a2** | `stock` | bypass | 42 | ~12.5 h |
| 2 | **a3** | `stock` | recompute | 42 | ~14 h |
| 3 | a4 / a5 / a6 | `rr` bypass / `stock` bypass / `stock` recompute | | 43 | ~40 h |
| 4 | a7 / a8 / a9 | same | | 44 | ~40 h |

Estimates are from the diagnostic's H100 step times (R/R 465 s, P/P 425 s; recompute adds about 5-14 %) plus 11
validation passes. Cap each arm at 17 h (`TRAIN_TIMEOUT=61200`, allocation `--time=17:45:00`).

- a1 + a2 is the result that matters most: does P/P + bypass stall on H100 while R/R + bypass keeps climbing?
- Run arms in priority order. If more than one 2 x 4 pair is free, run arms in parallel, each pair with **its own
  `<RLKR>` worktree** of `32a6ded5e`: `run.sh` holds a lock on its checkout and refuses a second concurrent run
  (exit 3).
- Stop after any priority level if the pool is needed elsewhere; report what finished.

## Rules

The recipe and bypass rounds' rules apply:
- Clean `<RLKR>` tree before and after.
- Both nodes exclusive, each with 4 idle GPUs.
- Report failures as they are, in `not-green-attempts/`.
- Rerun only with a new `RUN_TAG` (`RUN_SUFFIX=r` gives `p3h-a1r`).
- Push only the results branch.
- Redact as before.
- `git add -f` the logs, `git commit -s`, no AI attribution lines.
- No NCCL variables (none were set in the bypass round). Say in `SUMMARY.md` if you had to set any.

`run.sh` gives every run node-local Triton and Inductor caches; do not point `TRITON_CACHE_DIR` or
`TORCHINDUCTOR_CACHE_DIR` at shared storage.

**One failed gate is a result.** Let the run finish, report it, and do not rerun it. Reruns are only for an
infrastructure failure (node loss, preemption, timeout before step 100); say which.

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-phase3-20261217
git worktree add --detach <RLKR> FETCH_HEAD~1            # = 32a6ded5e; one worktree per concurrent pair
git -C <RLKR> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-phase3-20261217/README.md > <OUT>/README-phase3.md
git show FETCH_HEAD:h100-handoff/h3-phase3-20261217/run_arm.sh > <OUT>/run_arm.sh
ls <H3W>/data/av2k                                        # train + test parquet from the bypass round's B0
```

If `<H3W>/data/av2k` is gone, rebuild it with B0 of `handoff/h100-h3-bypass-diag-20261214` (same hashes) first.

Then per arm, one allocation:

```bash
salloc <partition/account> -N 2 --gpus-per-node=4 --exclusive --time=17:45:00
cd <RLKR>
bash <OUT>/run_arm.sh a1 <H3W> 2>&1 | tee <OUT>/a1.out
```

The run folder is `<H3W>/runs/<variant>-<layout>-p3h-<arm>/`: `rr-tp4cp1dp2-p3h-a1`, `stock-fsdp2sp2-p3h-a2` and so
on. Check the launcher line in `train.log` for `data.train_batch_size=16`, `rollout.n=8`, `ppo_mini_batch_size=16`,
`clip_ratio=1e-5`, `test_freq=10`, the seed, and `bypass_mode=True` on bypass arms only.

### Gate (R/R arms a1, a4, a7)

In `train.log`, on every step 1-100:
- `actor/ratio_mean:1.0`, `actor/ppo_kl:0.0`, `actor/pg_clipfrac:0.0`;
- `actor/rollout_corr/rlk_train_velocity_mismatch:0.0` and `rlk_train_mean_mismatch:0.0`.

The rollout digests are not logged in bypass mode (no old-log-prob stage), as in the bypass round: report that part
as not measured. Any other value is the result to report first: give the step, the metric and the lines around it.

### Record (all arms)

- Validation reward `val-core/minimax_h3_t2va/reward/mean@1` at steps 0, 10, ..., 100.
- Per step: `critic/rewards/mean`, `actor/pg_clipfrac`, `actor/ppo_kl`, `timing_s/step`.
- Median step time over steps 2-100, the wall time to step 100, and the first step where validation reaches 0.54.
- Peak memory per node from `smi_node*.csv`.

### Out of memory

The bypass round peaked at 80,957 MiB (R/R) and 67,447 MiB (P/P) per GPU at this shape, without validation. If an
arm runs out of memory (most likely during a validation pass), report it in `not-green-attempts/`, then rerun it
once with `RUN_SUFFIX=m` and `actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames=61` added to `OV` in
`run_arm.sh`; run the remaining arms the same way and say so.

### B200 reference (same commit, 2 nodes x 4 B200, av2k)

Mean validation reward over seeds 42-44 at steps 0, 10, ..., 100:

| Arm | Steps 0-100 |
|---|---|
| R/R + bypass | .414 .445 .464 .483 .496 .506 .517 .535 .546 .545 .559 |
| P/P + recompute | .417 .429 .452 .465 .480 .490 .497 .514 .526 .538 .549 |
| P/P + bypass | .415 .420 .436 .449 .464 .469 .469 .470 .472 .477 .484 |

Seed 42 at step 100: R/R + bypass .563, P/P + recompute .541, P/P + bypass .481. Same-seed runs are not bitwise
reproducible run to run (rewards drift from step 2), so expect seed-level differences from B200; the within-run R/R
gate must still be 0. One B200 validation pass took about 67 s.

## Return

Branch `handoff/h100-h3-phase3-results-20261217` on the RL-Kernel fork, containing:
- `a<N>/`: each run folder (`run_info.txt`, `summary.json`, `train.log`, `argv.txt`, `env.txt`, `build.log`,
  `build_check.txt`, `gpus_node*.txt`, `smi_node*.csv`, `ray_node*.log`) and `out/validation_data/*.jsonl`. Leave out
  every `.mp4`, `out/rollout_data/`, `lora-sync/` and every `.pt`.
- The `.out` files and `not-green-attempts/` if any.
- `SUMMARY.md` with one line per arm (exit, gate for R/R, steps done, median step time, wall time, peak per node),
  the validation table (arm x step 0-100), and which arms did not run.

Results may be pushed per priority level (a1 + a2 first), each push with its SHA reported. Redacted as before (no
host names, IPs, user names or absolute paths).
