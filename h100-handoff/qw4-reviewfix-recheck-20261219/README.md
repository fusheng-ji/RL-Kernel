# H100 handoff: RFC #923 QW4-14 + QW4-17 review-fix heads, 1 H100 (2026-12-19)

## Why

The 12-18 review fixes on RL-Kernel#1022 (QW4-14) and #1023 (QW4-17) have not run on H100:

- **`d267b4db8` (#1022):** the conv kernels take contiguous copies of strided slot indices and, in the backward, of
  non-contiguous `grad_y`. Two new tests cover this.
- **`ad404b17b` (#1023):** the recurrence and in-place decode launchers take a contiguous copy of strided slot
  indices. One new test with four cases covers this.

The QW4-17 stack carries the same conv fix as `32066e82b`; the patch matches `d267b4db8` except for line offsets.
For contiguous inputs the copies are no-ops. This round checks that on H100 with the full tests and the real-weight
checks.

| Tree | Commit | What |
|---|---|---|
| `T14` | `d267b4db8c0c2f784cef87d326863932ade2710f` | #1022 head |
| `T17` | `ad404b17bf6ad560facd2f821073c828cf3c8d7b` = parent of this README's commit | #1023 head |

Both heads are still stacked on #919's older head `c7094a661`. A trial rebase of the pre-fix trees onto #919's
current head `715cb65e0` was green on B200 and H100 (results `04f2633da`).

**Re-pin rule:** if #919 merges and the two PRs are rebased before this round is booked, this README is re-pinned
to the rebased heads in a new commit, and only that commit is run. Otherwise this round runs on the heads above,
and the PR bodies say so.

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

- `<E>`: the environment of the earlier QW4 rounds (torch 2.14.0+cu130, Triton 3.8, vLLM 0.33.0).
- `<WEIGHTS>`: the same five files of `Qwen/Qwen4-35B-A3B` at revision
  `849378c8db0d4537b7c6731738147378729d8920` (`config.json`, `model.safetensors.index.json`,
  shards `model-00031..33-of-00033.safetensors`). Reuse that download.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-reviewfix-recheck-20261219
git worktree add --detach <WT17> FETCH_HEAD~1                                     # T17
git fetch https://github.com/RL-Align/RL-Kernel.git d267b4db8c0c2f784cef87d326863932ade2710f
git worktree add --detach <WT14> d267b4db8c0c2f784cef87d326863932ade2710f         # T14
git -C <WT14> log -1 --format='%H %s'; git -C <WT17> log -1 --format='%H %s'
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > <OUT>/nvidia-smi.txt
```

If the `d267b4db8` fetch by SHA is refused, use `git fetch https://github.com/RL-Align/RL-Kernel.git pull/1022/head`
and check that `FETCH_HEAD` is `d267b4db8`.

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

- **R1:** 112 passed, 1 skipped (the vLLM 0.30.0-only agreement test), no failure. The new strided-slot and non-contiguous-gradient tests are among the passes.
- **R3:** 136 passed, 1 skipped, no failure. The new strided-slot decode test (4 cases) is among the passes.
- **R2, R4:** every layer exits 0 with `gates.all` true.
- **Not gated, reported only:** timing, and the vLLM decode comparison in R4. On H100 that comparison was
  bitwise in both earlier rounds; report what it shows now.
- **PASS** = all four hold. Any other count or a layer exit 1 is a FAIL: report it, do not rerun (see the
  bounded-rerun rule).

## B200 reference (same trees `T14` / `T17`)

One B200 GPU, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0. The worktrees were unchanged after the run.

- **R1 (`T14`):** 112 passed, 1 skipped. That is 110 + the 2 new tests.
- **R2 (`T14`):** all 9 layers exit 0 with `gates.all` true. Every field except timing matches the pre-fix run
  (trial tree `570543716`).
- **R3 (`T17`):** 136 passed, 1 skipped. That is 130 + the 2 conv tests + the 4 new decode cases.
- **R4 (`T17`):** all 9 layers exit 0 with `gates.all` true. The gates and the vLLM decode comparison match the
  pre-fix run (trial tree `0721451e7`). On B200 that comparison is not bitwise, as before; it was bitwise on H100.

## Return

Branch `handoff/h100-qw4-reviewfix-recheck-results-20261219` on the fork, from this README's commit, containing:

- `results/R1/tests.txt` and `results/R3/tests.txt`;
- `results/R2/` and `results/R4/` (every `layer*.json` and `.log`, and `summary.txt`);
- `results/env.txt`, `results/nvidia-smi.txt`, and `results/heads.txt` (the two `log -1` lines);
- `results/not-green-attempts/` if any.

Redact as above.
