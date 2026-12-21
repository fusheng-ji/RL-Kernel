# H100 handoff: RFC #923 QW4-14 + QW4-17 rebased heads, 1 H100 (2026-12-21)

**This replaces `handoff/h100-qw4-botfix-recheck-20261221` (`ff04f84b6`) and
`handoff/h100-qw4-reviewfix-recheck-20261219` (`aa9787ab2`). Neither was run. Do not run them: their QW4-17 tree
has the memory-layout bug below.**

## Why

RL-Kernel#1022 (QW4-14) and #1023 (QW4-17) were rebased onto #919's head `caf97161d`. H100 has not run these heads.
New since the last H100 round:

- **From #919, both trees:** sequence heads on grid x, contiguous recurrence `indices`, and a dense, 16-byte-aligned
  copy of `mixed_qkv` and `state` when they are not laid out that way.
- **#1022:** contiguous `indices` and `grad_y` for the conv kernels (`73a5d5780`); the conv check fails if vLLM is
  missing (`353c1d71f`).
- **#1023:** contiguous decode `indices` (`1579d0bfa`); offset buffers stay alive for captured CUDA graphs
  (`935ac944d`); decode's grid follows the kernel (`786b8cace`); decode bits do not depend on memory layout, and a
  badly laid-out state bank is rejected (`3b8ef72fb`).

| Tree | Commit | What |
|---|---|---|
| `T14` | `353c1d71f66535d01b995a991a73d3edfeaed7a4` | #1022 head |
| `T17` | `3b8ef72fbd939a12622fa608c7515288c0fc6f54` = parent of this README's commit | #1023 head |

**Re-pin rule:** if #919 changes and the two PRs are rebased again before this round is booked, this README is
re-pinned to the new heads in a new commit, and only that commit is run.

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
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-rebased-recheck-20261221
git worktree add --detach <WT17> FETCH_HEAD~1                                     # T17
git fetch https://github.com/RL-Align/RL-Kernel.git 353c1d71f66535d01b995a991a73d3edfeaed7a4
git worktree add --detach <WT14> 353c1d71f66535d01b995a991a73d3edfeaed7a4         # T14
git -C <WT14> log -1 --format='%H %s'; git -C <WT17> log -1 --format='%H %s'
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > <OUT>/nvidia-smi.txt
```

If the `353c1d71f` fetch by SHA is refused, use `git fetch https://github.com/RL-Align/RL-Kernel.git pull/1022/head`
and check that `FETCH_HEAD` is `353c1d71f`.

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

- **R1:** 125 passed, 1 skipped (the vLLM 0.30.0-only agreement test), no failure.
- **R3:** 158 passed, 1 skipped, no failure. `test_memory_layout_does_not_change_bits` (4 cases) and
  `test_more_sequence_heads_than_a_cuda_grid_y_axis` (2 cases) in `test_gdn_qwen4_recurrent_decode.py` are among
  the passes.
- **R2, R4:** every layer exits 0 with `gates.all` true.
- **Not gated, reported only:** timing, and the vLLM decode comparison in R4. On H100 that comparison was
  bitwise in both earlier rounds; report what it shows now.
- **PASS** = all four hold. Any other count or a layer exit 1 is a FAIL: report it, do not rerun (see the
  bounded-rerun rule).

## B200 reference

One B200 GPU per task, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0. The worktrees were unchanged after the run.
R3 and R4 ran the code of `T17`; after the run only line wrapping in `docs/operators/gdn.md` changed.

- **R1 (`T14`):** 125 passed, 1 skipped. **R3 (`T17`):** 158 passed, 1 skipped.
- **R2, R4:** all 9 layers exit 0 with `gates.all` true. Every field except timing matches the heads before the
  rebase, including the vLLM decode comparison. On B200 that comparison is not bitwise, as before; it was bitwise
  on H100.
- **Negative check:** the 4 layout cases fail without `3b8ef72fb`'s source change.

## Return

Branch `handoff/h100-qw4-rebased-recheck-results-20261221` on the fork, from this README's commit, containing:

- `results/R1/tests.txt` and `results/R3/tests.txt`;
- `results/R2/` and `results/R4/` (every `layer*.json` and `.log`, and `summary.txt`);
- `results/env.txt`, `results/nvidia-smi.txt`, and `results/heads.txt` (the two `log -1` lines);
- `results/not-green-attempts/` if any.

Redact as above.
