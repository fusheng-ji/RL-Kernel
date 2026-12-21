# H100 handoff: RFC #923 QW4-14 + QW4-17 review-fix heads, 1 H100 (2026-12-21)

**This replaces `handoff/h100-qw4-reviewfix-recheck-20261219` (`aa9787ab2`), which was never run. Do not run that one.**

## Why

The review fixes on RL-Kernel#1022 (QW4-14) and #1023 (QW4-17) have not run on H100:

- **12-18, both:** contiguous copies of strided slot indices and, in the conv backward, of `grad_y`
  (`d267b4db8`, `ad404b17b`).
- **12-21, #1022:** the same stride fix for the recurrence (`10ec8c958`); the conv check fails if vLLM is missing,
  and a test compares the whole state bank (`5d8c60e68`).
- **12-21, #1023:** those two (`297328cfd`, `60a5dd6ea`), and decode offset buffers stay alive for captured CUDA
  graphs (`847d61656`).

| Tree | Commit | What |
|---|---|---|
| `T14` | `5d8c60e6871b9d2cacd92f5cd5a839af8043241e` | #1022 head |
| `T17` | `847d61656cacd74b3b87291713eba2a658bc6ede` = parent of this README's commit | #1023 head |

Both heads are stacked on #919's older head `c7094a661`.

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
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-botfix-recheck-20261221
git worktree add --detach <WT17> FETCH_HEAD~1                                     # T17
git fetch https://github.com/RL-Align/RL-Kernel.git 5d8c60e6871b9d2cacd92f5cd5a839af8043241e
git worktree add --detach <WT14> 5d8c60e6871b9d2cacd92f5cd5a839af8043241e         # T14
git -C <WT14> log -1 --format='%H %s'; git -C <WT17> log -1 --format='%H %s'
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > <OUT>/nvidia-smi.txt
```

If the `5d8c60e68` fetch by SHA is refused, use `git fetch https://github.com/RL-Align/RL-Kernel.git pull/1022/head`
and check that `FETCH_HEAD` is `5d8c60e68`.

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

- **R1:** 118 passed, 1 skipped (the vLLM 0.30.0-only agreement test), no failure.
- **R3:** 145 passed, 1 skipped, no failure. `test_cuda_graph_survives_offset_cache_growth` is among the passes.
- **R2, R4:** every layer exits 0 with `gates.all` true.
- **Not gated, reported only:** timing, and the vLLM decode comparison in R4. On H100 that comparison was
  bitwise in both earlier rounds; report what it shows now.
- **PASS** = all four hold. Any other count or a layer exit 1 is a FAIL: report it, do not rerun (see the
  bounded-rerun rule).

## B200 reference (same trees `T14` / `T17`)

One B200 GPU per task, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0. The worktrees were unchanged after the run.

- **R1 (`T14`):** 118 passed, 1 skipped. **R3 (`T17`):** 145 passed, 1 skipped.
- **R2, R4:** all 9 layers exit 0 with `gates.all` true. Every field except timing matches the 12-18 heads,
  including the vLLM decode comparison. On B200 that comparison is not bitwise, as before; it was bitwise on H100.
- **Negative check:** the new strided-slot recurrence test fails on `d267b4db8`'s sources, and the cache-growth test
  fails on `ad404b17b`'s.

## Return

Branch `handoff/h100-qw4-botfix-recheck-results-20261221` on the fork, from this README's commit, containing:

- `results/R1/tests.txt` and `results/R3/tests.txt`;
- `results/R2/` and `results/R4/` (every `layer*.json` and `.log`, and `summary.txt`);
- `results/env.txt`, `results/nvidia-smi.txt`, and `results/heads.txt` (the two `log -1` lines);
- `results/not-green-attempts/` if any.

Redact as above.
