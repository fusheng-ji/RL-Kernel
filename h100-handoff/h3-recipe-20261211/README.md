# H100 handoff: the packaged H3 recipe (`scripts/h3_verl_omni/`), 2 x 4 H100 (2026-12-11)

## Why

RFC #420. RL-Align/RL-Kernel#1090 packages the MiniMax-H3 x verl-omni G6 run as a recipe:
- `scripts/h3_verl_omni/`: `env.sh`, `setup.sh`, `run.sh`, a lock file, `slurm/h3.sbatch` and a README;
- `docker/Dockerfile.h3`.

It is verified on B200 only, and the PR stays a draft until it runs on H100. This round runs it **as a new user
would**, following its README: a fresh environment from the lock, then gate, R/R and stock with the recipe's own
scripts. It does not use the G6 rounds' scripts or envs.

**Code:** `<RLKR>` = this README's parent commit, `70fd7c5f0` (the head of #1090). verl-omni is cloned by
`setup.sh` at the pinned fork commit `d87ba13`, the same checkout as rounds C and D.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **R0** | `setup.sh env` + `setup.sh data` in a fresh workspace (`<H3W>`) | one H100 node (or login node + one GPU node, see R0) | 20-40 min (env); data depends on reuse |
| **R1** | `run.sh gate` (2 steps), 2 x 4 H100 | 2 x 4 H100, exclusive | 15-20 min |
| **R2 + R3** | `run.sh rr` then `run.sh stock`, 8 steps each, **same allocation, back to back** | 2 x 4 H100, exclusive | 60-70 min |
| **R4** (optional) | `run.sh rr` with `ACTOR_CP=2 ACTOR_DP=1` (TP4 x CP2), 8 steps | 2 x 4 H100, exclusive | 20-30 min |
| **R5** (optional) | the image: the README's enroot (or Apptainer) build, then R1 inside it (`CONTAINER=`) | build: one node; run: 2 x 4 H100 | 40-60 min |

Order: R0 → R1 → R2+R3 → R4 → R5. If the allocation has room for only one 2 x 4 slot, R1 then R2+R3.

## Rules

The G6 rounds' rules apply:
- Clean trees before and after.
- Both nodes exclusive, each with 4 idle GPUs. `run.sh` exits 96 otherwise.
- Report failures as they are, in `not-green-attempts/`.
- Rerun only with a new `RUN_TAG`.
- Push only the results branch.
- Redact as round 1.
- `git add -f` the logs, `git commit -s`, no AI attribution lines.

Do not install into the G6 envs. The recipe makes its own venv under `<H3W>`; `setup.sh env` installs into that
venv only.

Request GPUs explicitly (`--gpus-per-node=4` or `--gres=gpu:4`). The recipe's README notes that `--exclusive`
alone may give a node without its GPUs.

NCCL: if the G6 rounds needed their two NCCL/Gloo variables on these nodes, export the same two in the shell that
submits (`slurm/h3.sbatch` passes the environment through). Say which ones in `SUMMARY.md`. Set no others.

## R0: setup

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-recipe-20261211
git worktree add --detach <RLKR> FETCH_HEAD~1          # = 70fd7c5f0
git -C <RLKR> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-recipe-20261211/README.md > <OUT>/README-recipe.md
cd <RLKR>
export H3_E2E_ROOT=<H3W>                               # a fresh directory on shared storage, seen by both nodes
bash scripts/h3_verl_omni/setup.sh system              # only if you have root on the node; else skip it and
                                                       # say which of its packages the host already has
bash scripts/h3_verl_omni/setup.sh env  2>&1 | tee <OUT>/R0-env.log
bash scripts/h3_verl_omni/setup.sh data 2>&1 | tee <OUT>/R0-data.log
bash scripts/h3_verl_omni/setup.sh check 2>&1 | tee <OUT>/R0-check.log
```

- **`setup.sh env`.**
  - It needs network access to PyPI, the PyTorch cu130 index and GitHub.
  - If GPU nodes have no network, run `env` and `data` on a login node with the same OS and CPU architecture.
    Then run `check` on a GPU node.
- **`setup.sh data`.** Every file already present is reused.
  - **Reusing local weights.** To save the ~210 GB download, link the copy the G6 rounds use to
    `<H3W>/models/MiniMax-H3`, but only if it is MiniMaxAI/MiniMax-H3 at revision `42ed227ee7df40d41602854ae760620d6eb651fe`.
    `setup.sh data` then checks every shard and skips the download. Do the same for `larger_clap_general` and
    `imagebind_huge.pth`; the ImageBind sha256 is checked either way.
  - **FlashAttention 3 for the stock arm.** On Hopper `data` also stages the FA3 kernel into `<H3W>/hf-home`. If
    that cannot reach the Hub, copy the FA3 Hub cache of round 2's task F into `<H3W>/hf-home` and say so.
- **Expected.**
  - `env` ends with `h3 env ok`.
  - `data` ends with `data ok` and the ImageBind line reads `OK`.
  - `check` prints the versions: torch `2.14.0+cu130`, vLLM `0.33.0`.
- **If it fails.** A failure of `env` or `data` is a result: report it with its log. Run nothing else, because R1-R5
  need this environment.

## R1: gate

```bash
cd <RLKR>
export H3_E2E_ROOT=<H3W>
NNODES=2 VARIANT=gate sbatch <partition/account> -N 2 --gpus-per-node=4 --exclusive --time=01:00:00 \
  --output=<OUT>/r1-%j.out --export=ALL,RUN_TAG=r1 scripts/h3_verl_omni/slurm/h3.sbatch
```

**Expected.** `<H3W>/runs/gate-tp4cp1dp2-r1/`:
- `run_info.txt` ends with `exit 0`;
- `python scripts/h3_verl_omni/summarize.py --brief <run dir>` (with the recipe venv's python) says
  `R/R gate PASS on every step` for steps 1-2 (0 mismatch, 192
  rollout and 96 training digests, `logprob_abs_diff_max` 0).

Step 2 should be near round D's D1 (71.76 s, medians of steps 2-8; one step varies more). Peak per GPU should be
about 80,000 of 95,830 MiB.

**B200 reference** (this commit's scripts, 2 x 4 B200): step 2 49.54 s, peak 77,354 MiB.

## R2 + R3: R/R then stock, same nodes

```bash
salloc <partition/account> -N 2 --gpus-per-node=4 --exclusive --time=02:30:00
# inside the allocation, from <RLKR>, with H3_E2E_ROOT=<H3W> (and the NCCL variables, if any) exported:
export NNODES=2
unset SLURM_CPUS_PER_TASK SLURM_CPU_BIND SLURM_TRES_PER_TASK
RUN_TAG=r2 srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
  bash scripts/h3_verl_omni/run.sh rr    2>&1 | tee <OUT>/r2.out
RUN_TAG=r3 srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
  bash scripts/h3_verl_omni/run.sh stock 2>&1 | tee <OUT>/r3.out
```

This is exactly what `slurm/h3.sbatch` does, twice in one allocation, so both arms run on the same nodes.

**Expected:**
- **R2** (`runs/rr-tp4cp1dp2-r2/`):
  - Exit 0, steps 1-8, R/R gate PASS on every step.
  - The launcher line in `train.log` has `rl_kernel_h3.tp=4 cp=1 dp=2 rollout_tp=0`, `attention=fa4`, `cp_mode=ulysses`.
  - Reference, D1 (round D, same stack, G6 scripts): 71.76 s (gen 28.17, old_log_prob 8.11, update_actor 28.41,
    update_weights 4.95), peak 79,999 MiB. The recipe should be within ~5 %.
- **R3** (`runs/stock-fsdp2sp2-r3/`):
  - Exit 0, steps 1-8. Stock has no R/R gate: report `logprob_abs_diff_max` per step, non-zero as in D2.
  - `train.log` shows `attn_backend` `_flash_3_varlen_hub`, which `run.sh` selects on Hopper.
  - Reference, D2: 74.71 s (gen 28.63, old_log_prob 13.25, update_actor 25.00, update_weights 5.50), peak 62,747 MiB.
- **R2 / R3 ratio.** Report it; D1 / D2 was 0.961.
- **A non-zero R/R mismatch on any step** is the result to report first: give the step, the metric and the
  `train.log` lines around it, and let the run finish.

## R4 (optional): TP4 x CP2

As R1's `sbatch`, with `VARIANT=rr`, `RUN_TAG=r4` and `ACTOR_CP=2 ACTOR_DP=1` added to `--export`.

**Expected:** `runs/rr-tp4cp2dp1-r4/`, exit 0, gate PASS on every step. The B200 reference (this commit, 2 x 4)
is 82.69 s with peak 80,086 MiB.

An out-of-memory on H100 is a result: report it with the peak lines of `smi_node*.csv`.

## R5 (optional): the image

Only if these nodes have enroot or Apptainer.
1. Build the image with the README's "With the image" section, the enroot path (`docker build` if Docker is
   available).
2. Run R1 with `CONTAINER=<image>` and `RUN_TAG=r5`.

**Expected:**
- The build log shows `h3 env ok` inside the image.
- `ldconfig -p | grep libibverbs.so.1` inside the image finds the library: the image must carry the InfiniBand
  user-space libraries, and `run.sh` warns if it does not.
- The gate passes as in R1, and step 2 is within ~5 % of R1. Without InfiniBand, cross-node steps were several
  times slower on B200.

## Return

Branch `handoff/h100-h3-recipe-results-20261211` on the RL-Kernel fork, containing:
- `R0/`: the three setup logs, plus `pip freeze` of `<H3W>/venv`.
- `R1/`-`R5/`: each run folder (`run_info.txt`, `summary.json`, `train.log`, `argv.txt`, `env.txt`, `build.log`,
  `build_check.txt`, `gpus_node*.txt`, `smi_node*.csv`, `ray_node*.log`, `*.warn` if any). Leave out `out/`,
  `lora-sync/` and every `.pt`.
- The `.out` files and `not-green-attempts/` if any.
- A `SUMMARY.md` with:
  - one line per task (exit, gate, medians of steps 2-8, peak per node);
  - the R2 / R3 ratio;
  - which NCCL variables were set;
  - whether the weights were reused or downloaded.

Redacted as round 1 (no host names, IPs, user names or absolute paths).
