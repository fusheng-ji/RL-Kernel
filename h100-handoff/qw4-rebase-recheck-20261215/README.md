# H100 handoff: RFC #923 QW4-14 + QW4-17 recheck on RL-Kernel#919's current head, 1 H100 (2026-12-15)

## Why

RL-Kernel#1022 (QW4-14) and #1023 (QW4-17) are stacked on #919 at `c7094a661`. #919's head has since moved
to `715cb65e0`, which merges main's SwiGLU work into it and touches no GDN, `linear_attn` or Qwen4 file.
The two PRs will be rebased once #919 lands. This round runs both PRs' checks on a local trial rebase onto
`715cb65e0`, so a break from the new base shows up before then.

The trial trees differ from the tested PR heads (`2b2def875`, `190fbb99c`) only by #919's merge. The same
files changed, and none of them are GDN files.

| Tree | Commit | What |
|---|---|---|
| `T14` | `570543716e0809294f0599be0907e54e2e4a4749` | QW4-14 (#1022 head `2b2def875`) replayed on `715cb65e0` |
| `T17` | `0721451e76517118d7f46fa8dac9b8f8938cda4b` = parent of this README's commit | QW4-17 (#1023) replayed on `T14`; the duplicate docs fix `190fbb99c` drops out, because `T14` already has it |

| Task | Tree | What | Hardware | Time (est.) |
|---|---|---|---|---|
| **R1** | `T14` | `tests/ops/linear_attn` | 1 H100 | 5 min |
| **R2** | `T14` | real-weight conv check, GDN layers 0 1 2 4 5 6 8 9 10 | 1 H100 | 25 min |
| **R3** | `T17` | `tests/ops/linear_attn` | 1 H100 | 5 min |
| **R4** | `T17` | real-weight decode check, same 9 layers | 1 H100 | 25 min |

**Time cap: 1.5 h for the whole round.** Stop at the cap and return what exists.

## Rules (unchanged)

- Detached worktrees. `git status --porcelain --untracked-files=no` must be empty before and after. Change no file.
- No `_C` build is needed (the GDN operators are Triton).
- Record `torch`, `triton`, `vllm` versions and the device name.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- **One bounded rerun:** a task that fails before its first test or layer starts (import error, CUDA init, missing
  file, a lost node) may be rerun once. Put the first attempt in `not-green-attempts/`. A failure inside a test or
  a layer gate is a result, not a reason to rerun.
- Push only the results branch. No PR, no comment.
- Redact cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and email.
- `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

- `<E>`: the environment of the QW4-14 / QW4-17 rounds (torch 2.14.0+cu130, Triton 3.8, vLLM 0.33.0).
- `<WEIGHTS>`: the same five files of `Qwen/Qwen4-35B-A3B` at revision
  `849378c8db0d4537b7c6731738147378729d8920` (`config.json`, `model.safetensors.index.json`,
  shards `model-00031..33-of-00033.safetensors`). Reuse that download.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-rebase-recheck-20261215
git worktree add --detach <WT17> FETCH_HEAD~1                                     # T17
git worktree add --detach <WT14> 570543716e0809294f0599be0907e54e2e4a4749         # T14
git -C <WT14> log -1 --format='%H %s'; git -C <WT17> log -1 --format='%H %s'
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > <OUT>/nvidia-smi.txt
```

## R1 + R2: QW4-14 on `T14` (one GPU)

```bash
cd <WT14> && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT14> python -m pytest -v -p no:cacheprovider -rfs tests/ops/linear_attn \
  > <OUT>/R1/tests.txt 2>&1
for L in 0 1 2 4 5 6 8 9 10; do
  extra=""; [ $L = 0 ] || extra="--skip-shard-hash --repeats 20"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT14> python tools/validation/models/qwen4/qwen4_gdn_projection_conv_check.py \
    --weights <WEIGHTS> --layer $L $extra --out <OUT>/R2/layer$L.json > <OUT>/R2/layer$L.log 2>&1
  echo "layer $L exit=$?" >> <OUT>/R2/summary.txt
done
```

## R3 + R4: QW4-17 on `T17` (one GPU)

```bash
cd <WT17> && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT17> python -m pytest -v -p no:cacheprovider -rfs tests/ops/linear_attn \
  > <OUT>/R3/tests.txt 2>&1
for L in 0 1 2 4 5 6 8 9 10; do
  extra=""; [ $L = 0 ] || extra="--skip-shard-hash --skip-timing"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT17> python tools/validation/models/qwen4/qwen4_gdn_recurrent_decode_check.py \
    --weights <WEIGHTS> --layer $L $extra --out <OUT>/R4/layer$L.json > <OUT>/R4/layer$L.log 2>&1
  echo "layer $L exit=$?" >> <OUT>/R4/summary.txt
done
```

Each tool exits 1 if any gate fails. Keep going and report it.

## Pass / fail

- **R1:** 110 passed, 1 skipped (the vLLM 0.30.0-only agreement test), no failure. This is the same count as the
  H100 QW4-14 round at `2b2def875`'s code.
- **R3:** 130 passed, 1 skipped, no failure (same as the H100 QW4-17 round).
- **R2, R4:** every layer exits 0 with `gates.all` true.
- **Not gated, reported only:** timing, and the vLLM decode comparison in R4. On H100 that comparison was
  bitwise in the earlier round; report what it shows now.
- **PASS** = all four hold. Any other count or a layer exit 1 is a FAIL: report it, do not rerun (see the
  bounded-rerun rule).

## B200 reference (same trees `T14` / `T17`)

One B200 GPU, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0. The worktrees were unchanged after the run.

- **R1 (`T14`):** 110 passed, 1 skipped (the vLLM 0.30.0-only agreement test).
- **R2 (`T14`):** all 9 layers exit 0 with `gates.all` true.
- **R3 (`T17`):** 130 passed, 1 skipped.
- **R4 (`T17`):** all 9 layers exit 0 with `gates.all` true.

These are the same counts and gates as at the PR heads `2b2def875` / `190fbb99c`, before the rebase.

## Return

Branch `handoff/h100-qw4-rebase-recheck-results-20261215` on the fork, from this README's commit, containing:

- `results/R1/tests.txt` and `results/R3/tests.txt`;
- `results/R2/` and `results/R4/` (every `layer*.json` and `.log`, and `summary.txt`);
- `results/env.txt` and `results/nvidia-smi.txt`;
- `results/not-green-attempts/` if any.

Redact as above.
