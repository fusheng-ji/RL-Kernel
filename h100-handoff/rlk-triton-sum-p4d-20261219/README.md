# H100 handoff P4d: #1067 after its merge of main, on one H100 (2026-12-19)

## Why

#1067 (`fix/triton-sum-fixed-tree`, into `main`) replaces `tl.sum` in the shared Triton RL kernels with a fixed adjacent-pair tree. P4 (`c0f48e085`) and P4c (`2e7cb5e8d`) ran it on H100. Since then `main` merged #941, which rewrote the same GRPO group kernel (`_group_norm_kernel` in `grpo_loss.py`) with `pair_tree_sum` and FP fusion off. #1067 now merges `main` (head `c109a2479`) and takes `main`'s `grpo_loss.py` unchanged. The other kernels are as in `2e7cb5e8d`.

What has to hold on H100, as it does on B200 (`reference/b200/`):

1. the PR's test file list fails no test at `c109a2479` that does not also fail on `main`;
2. the `grpo` digests at `c109a2479` equal `main`'s, and every other digest equals `2e7cb5e8d`'s, in each Triton venv;
3. no non-`grpo` digest at `c109a2479` differs between Triton 3.7.1 and 3.8.0.

## Code

Three clean, detached, **unbuilt** worktrees of RL-Kernel. Nothing to compile.

```bash
git -C <clone> fetch https://github.com/RL-Align/RL-Kernel.git 3c483c62317f6627c0210f936aa226e275eaaac3
git -C <clone> fetch https://github.com/fusheng-ji/RL-Kernel.git fix/triton-sum-fixed-tree
git -C <clone> rev-parse FETCH_HEAD     # must be c109a247989bde91af152cdba3aafa61900b400a
git -C <clone> worktree add --detach <WM> 3c483c62317f6627c0210f936aa226e275eaaac3   # main, merged into #1067
git -C <clone> worktree add --detach <WP> 2e7cb5e8d022082bb5caad2d1b3613dd21721b1a   # #1067 before the merge (P4c)
git -C <clone> worktree add --detach <WN> c109a247989bde91af152cdba3aafa61900b400a   # #1067's head
```

`p4d.sh` also uses P4's `sum_probe.py` (`../rlk-triton-sum-20261208/`) from this handoff branch.

## Environment

| Variable | What |
|---|---|
| `WM`, `WP`, `WN` | the three worktrees above |
| `V` | P4's Triton 3.7.1 venv (torch 2.13) |
| `VO` | P4's Triton 3.8.0 venv (torch 2.14) |
| `THIS_DIR` | this folder |
| `OUT` | `<OUT>/P4d` |
| `GPU` | optional, the GPU index to use (default 0) |

Install nothing. Do not set `PYTORCH_CUDA_ALLOC_CONF`. The script keeps Triton caches and temporary files in a work folder inside `OUT` and sets `TMPDIR` there, because some nodes clear `/tmp` during a job (on B200 that made ptxas fail). Remove `OUT/.work-*` after the run.

## Hardware and time

One H100, not shared with another job. The test cases that need 2 or 4 GPUs skip. On B200 the whole script took 647 s. Ask for `--time=01:00:00`.

## Commands

```bash
export WM=<WM> WP=<WP> WN=<WN> V=<V> VO=<VO> OUT=<OUT>/P4d THIS_DIR=<THIS_DIR>
mkdir -p $OUT
bash $THIS_DIR/p4d.sh > $OUT/P4d.log 2>&1
```

To resume, run only the remaining stages, for example `STAGES="probe summary" bash $THIS_DIR/p4d.sh`. The stages are `test probe summary`.

## Expected

`summary.json` has `ok` true when all 7 gates hold. B200 values are in `reference/b200/`.

- **Trees.** `trees.txt`: `m`, `p`, `n` at the three commits above, each `dirty=0 built=0`. `versions.txt`: `7` torch 2.13 / Triton 3.7.1, `8` torch 2.14 / Triton 3.8.0.
- **Exits.** `probe-*` and `summary` end `exit=0`. `test-*` may end `exit=1` when a test fails in both trees.
- **Gate `tests_7` / `tests_8`.** `new_failures` is empty: every id in `test-n<v>-failed.txt` is also in `test-m<v>-failed.txt`. B200: `n7` 2 failed, 526 passed, 154 skipped; `n8` 1 failed, 496 passed, 185 skipped; the failures are `TestSingleRank::test_dispatch_resolves_this_backend` (both venvs) and `test_registry_dispatches_rms_norm` (Triton 3.7.1), the same on `main`.
- **Gate `grpo_as_main_<v>` / `rest_as_before_<v>`.** True in each venv.
- **Gate `rest_same_across_tritons`.** True. Reported: `differ_across_tritons` lists 25 of 58 digests for `m` on B200, and none for `p` or `n`. (58 are the string digests of `sum_probe.py`; its `compare` also prints 3 boolean checks, which is the 61 in the PR.) On H100, P4 found 23 for `main`'s earlier commit.

A failing test, a byte difference or an out-of-memory error is a finding, not something to retry: send it with its log.

## Sending results back

Add `results/P4d/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include `P4d.log`, `exits.txt`, `trees.txt`, `gpus.txt`, `versions.txt`, `summary.json`, `summary.log`, and every `test-*` and `probe-*` `.json`, `.txt` and `.log`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id, environment name or absolute path in any file. Check that every JSON still parses. Push only that branch. No PR, no comment.
