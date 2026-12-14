# H100 handoff: the H3 bypass / clip diagnostic on 2 x 4 H100 (2026-12-14)

## Why

RFC #420. The question is whether train/inference consistency (R/R) gives better training curves.

In the upstream verl-omni recipe the trainer recomputes the old log-prob, and the rollout log-prob never enters the
loss. In that recipe R/R and stock (P/P) end level on B200: val .562 vs .566, 3 seeds x 100 steps.

With `algorithm.rollout_correction.bypass_mode=True`, the rollout log-prob is the old log-prob and the recompute
pass is skipped. With one mini-batch per step, the PPO ratio is then taken before any update, so it measures only the
rollout/train mismatch:
- R/R: the ratio must be exactly 1 on every sample;
- P/P: the ratio is off by the mismatch, and flow-GRPO's clip (`diffusion_loss.clip_ratio`, recipe default 1e-4)
  drops the gradient of the samples it clips.

On B200 the P/P mismatch is about 1e-5 per sample. It clips almost nothing at 1e-4, about half the samples at 1e-5
and nearly all at 1e-6; the B200 reference table is in R2. In a 100-step B200 run at clip 1e-5, P/P bypass stalls
(val .481) while R/R bypass reaches .563.

On H100 the P/P log-prob gap is larger: the recipe's stock run had `logprob_abs_diff_max` up to 3.5e-4, against
about 1e-4 on B200. This round measures whether P/P already clips at the recipe's default clip of 1e-4 on H100.

**Code:** `<RLKR>` = this README's parent commit, `32a6ded5e`, the head of #1090 as merged into `test-h3`. It differs
from `70fd7c5f0`, which the recipe round (`h3-recipe-20261211`) ran, only in `container.sh` (it passes the
batch-shape variables into the container) and a comment in `run.sh`. These runs use the host venv, not the image.
verl-omni stays at the pinned fork commit `d87ba13`.

**Environment:** reuse the recipe round's workspace `<H3W>` (its `setup.sh env` + `data`, R0 of
`h3-recipe-20261211`). Nothing is installed.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **B0** | build the av2k prompt set into `<H3W>/data/av2k` | login node, network to GitHub | 5 min |
| **B1 + B2** | clip 1e-4: R/R, then P/P, 8 steps each, same allocation | 2 x 4 H100, exclusive | ~3 h |
| **B3 + B4** | clip 1e-5: R/R, then P/P | 2 x 4 H100, exclusive | ~3 h |
| **B5 + B6** (optional) | clip 1e-6: R/R, then P/P | 2 x 4 H100, exclusive | ~3 h |

Order: B0 → B1+B2 → B3+B4 → B5+B6. B1+B2 is the result that matters most; if time runs short, stop after B4.

## Rules

The recipe round's rules apply:
- Clean `<RLKR>` tree before and after.
- Both nodes exclusive, each with 4 idle GPUs.
- Report failures as they are, in `not-green-attempts/`.
- Rerun only with a new `RUN_TAG`.
- Push only the results branch.
- Redact as before.
- `git add -f` the logs, `git commit -s`, no AI attribution lines.

`run.sh` gives every run node-local, run-unique Triton and Inductor caches (`/tmp/h3tc<pid>`, `/tmp/h3ti<pid>`).
Do not point `TRITON_CACHE_DIR` or `TORCHINDUCTOR_CACHE_DIR` at shared storage.

NCCL: export the same variables as the recipe round, if any, and say which in `SUMMARY.md`.

**One failed gate is a result.** Let the run finish, report it, and do not rerun it. The only allowed rerun is the
out-of-memory fallback under B1-B6.

## B0: the av2k prompt set

The B200 diagnostic used 2,048 AudioCaps captions that name a visible sound source. They are not in the repository;
build them from the public AudioCaps CSVs with this folder's `build_av2k.py`:

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-bypass-diag-20261214
git worktree add --detach <RLKR> FETCH_HEAD~1           # = 32a6ded5e, a new worktree
git -C <RLKR> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-bypass-diag-20261214/README.md > <OUT>/README-bypass.md
git show FETCH_HEAD:h100-handoff/h3-bypass-diag-20261214/build_av2k.py > <OUT>/build_av2k.py
mkdir -p <OUT>/audiocaps <OUT>/av2k-src
for s in train val; do
  curl -fsSL -o <OUT>/audiocaps/$s.csv https://raw.githubusercontent.com/cdjkim/audiocaps/master/dataset/$s.csv
done
sha256sum <OUT>/audiocaps/train.csv <OUT>/audiocaps/val.csv
<H3W>/venv/bin/python <OUT>/build_av2k.py <OUT>/audiocaps <RLKR>/scripts/h3_verl_omni/prompts <OUT>/av2k-src
sha256sum <OUT>/av2k-src/train.txt <OUT>/av2k-src/test.txt
<H3W>/venv/bin/python <RLKR>/scripts/h3_verl_omni/make_prompts.py <OUT>/av2k-src <H3W>/data/av2k
```

**Expected:**

| File | sha256 |
|---|---|
| `audiocaps/train.csv` | `c0c5223db682b3bf724ce7e7ce58d5b36929f74572e8526a7211f92d2eef7c8e` |
| `audiocaps/val.csv` | `dab1c96641d5f3053ddb99dca3949450da9a75737bda53e11cc0aa8b102be0c3` |
| `av2k-src/train.txt` (2,048 lines) | `f0f026d1d710b28ea17917737a48cc210c94e0c5d23fd6e66b81332d8a2ff25b` |
| `av2k-src/test.txt` (64 lines) | `1c5d7e994a8dfa098604133c6c630ef71c3e5e314f8506616185d1fb66258669` |

The builder prints `train 2048 test 64`.
- If the CSV hashes differ, the upstream files changed. Go on, record the hashes, and say so in `SUMMARY.md`.
- If the txt hashes differ while the CSVs match, stop and report it.
- If GitHub is unreachable, use the G6 prompts (`DATA_DIR` unset, 16 train prompts) and say so. The ratio and clip
  statistics are still the result; only the prompt set differs from B200.

## B1-B6: the arms

One 2 x 4 allocation per pair. Inside it, from `<RLKR>`, with `H3_E2E_ROOT=<H3W>` and the NCCL variables (if any)
exported:

```bash
salloc <partition/account> -N 2 --gpus-per-node=4 --exclusive --time=03:30:00
export NNODES=2 STEPS=8 TRAIN_PROMPTS=16 ROLLOUT_N=8 MINI_BATCH_PROMPTS=16 DATA_DIR=<H3W>/data/av2k TRAIN_TIMEOUT=5400
unset SLURM_CPUS_PER_TASK SLURM_CPU_BIND SLURM_TRES_PER_TASK
CLIP=1e-4                                                 # B1+B2; 1e-5 for B3+B4, 1e-6 for B5+B6
OV=(actor_rollout_ref.actor.optim.lr=1e-4 data.seed=42 actor_rollout_ref.rollout.seed=42
    actor_rollout_ref.rollout.algo.sde_window_seed=42
    algorithm.rollout_correction.bypass_mode=True actor_rollout_ref.actor.diffusion_loss.clip_ratio=$CLIP)
RUN_TAG=b1 srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
  bash scripts/h3_verl_omni/run.sh rr    "${OV[@]}" 2>&1 | tee <OUT>/b1.out
RUN_TAG=b2 srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
  bash scripts/h3_verl_omni/run.sh stock "${OV[@]}" 2>&1 | tee <OUT>/b2.out
```

`RUN_TAG` per arm:

| Arm | `RUN_TAG` | Variant | Clip |
|---|---|---|---|
| B1 | `b1` | `rr` | 1e-4 |
| B2 | `b2` | `stock` | 1e-4 |
| B3 | `b3` | `rr` | 1e-5 |
| B4 | `b4` | `stock` | 1e-5 |
| B5 | `b5` | `rr` | 1e-6 |
| B6 | `b6` | `stock` | 1e-6 |

The run folders are `<H3W>/runs/rr-tp4cp1dp2-b<N>/` and `stock-fsdp2sp2-b<N>/`. Check each launcher line in
`train.log` for:
- `data.train_batch_size=16`, `rollout.n=8`, `ppo_mini_batch_size=16`;
- `bypass_mode=True` and the clip.

### Gate (R/R arms B1, B3, B5)

In `train.log`, on every step 1-8:
- `actor/ratio_mean:1.0`, `actor/ppo_kl:0.0`, `actor/pg_clipfrac:0.0`;
- `actor/rollout_corr/rlk_train_velocity_mismatch:0.0` and `rlk_train_mean_mismatch:0.0`;
- the rollout gate 0 (`summarize.py --brief` says `R/R gate PASS on every step`).

Any other value is the result to report first: give the step, the metric and the lines around it.

### Record (P/P arms B2, B4, B6)

P/P has no gate. Report per step 1-8:
- `actor/ratio_mean`, `actor/ratio_std`, `actor/ppo_kl`;
- `actor/pg_clipfrac`, `pg_clipfrac_lower`, `pg_clipfrac_higher`;
- `rollout_corr/log_ppl_abs_diff` and `rollout_corr/log_ppl_diff_max`;
- `critic/rewards/mean`.

### Out of memory

These arms use 16 prompts x 8 samples per step, 8 x the recipe round's 4 x 4. On B200 the R/R arm peaked at
81,340 MiB per GPU. If an arm runs out of memory:
- report it with the peak lines of `smi_node*.csv`, in `not-green-attempts/`;
- rerun that arm once with `TRAIN_PROMPTS=8 MINI_BATCH_PROMPTS=8` (still one mini-batch per step) and `RUN_TAG`
  suffix `m` (e.g. `b1m`);
- run the rest of the round at that shape and say so.

### B200 reference (same commit, 2 x 8 B200 nodes using 4 GPUs each, av2k, seed 42)

| Clip | Job (R/R, P/P) | R/R steps 1-8 | P/P `ppo_kl` (step 1 / steps 2-8) | P/P `pg_clipfrac` (steps 1-8) |
|---|---|---|---|---|
| 1e-4 | 1337807, 1337808 | ratio 1.0, ppo_kl 0, clipfrac 0, train gate 0 | 9.1e-7 / 2.9e-6 to 2.3e-5 | 0 to 0.016 |
| 1e-5 | 1337812, 1337813 | same | 1.1e-6 / 3.8e-6 to 2.3e-5 | 0.17 to 0.76 |
| 1e-6 | 1337814, 1337815 | same | 8.7e-7 / 3.7e-6 to 2.3e-5 | 0.87 to 0.97 |

- B200 step times: R/R 268-291 s, P/P 252-269 s (phases at step 2 for R/R: gen 126, update_actor 135,
  update_weights 4 s).
- Peak per GPU: R/R 81,340 MiB, P/P 69,350 MiB.
- Expect H100 steps 2-2.5 x longer.
- The B200 arms also ran one validation pass before step 1. The G6 launchers here run none
  (`val_before_train=False`, `test_freq=-1`); this does not change the ratio or clip statistics.

## Not covered

- Training curves: 8 steps only measure the mismatch and the clipping, not convergence.
- Recompute mode and mini-batches > 1.
- More than one seed.
- The image.

## Return

Branch `handoff/h100-h3-bypass-diag-results-20261214` on the RL-Kernel fork, containing:
- `B0/`: the four sha256 lines, the builder's output, and whether the G6 fallback was used. Do not commit the CSVs or
  the parquet files.
- `B1/`-`B6/`: each run folder (`run_info.txt`, `summary.json`, `train.log`, `argv.txt`, `env.txt`, `build.log`,
  `build_check.txt`, `gpus_node*.txt`, `smi_node*.csv`, `ray_node*.log`). Leave out `out/`, `lora-sync/` and every
  `.pt`.
- The `.out` files and `not-green-attempts/` if any.
- `SUMMARY.md` with:
  - one line per arm: exit, gate (R/R) or the P/P per-step table, median step time of steps 2-8, peak per node;
  - which NCCL variables were set.

Redacted as before (no host names, IPs, user names or absolute paths).
