# H100 handoff P4: fixed-order sums in the generic Triton RL kernels, on one node of 4 H100 (2026-12-08)

## Why

Six shared Triton kernels sum with `tl.sum`: `grpo_loss`, `ratio_kl`, `batch_invariant_logp`, `linear_logp`, `vocab_parallel_logp` and the shared `rmsnorm`. `tl.sum` leaves the order of the additions to Triton's lowering, so on B200 the same source gives different bytes under Triton 3.7.1 and 3.8.0: on upstream main, 26 of 61 output digests differ.

The fork branch `fix/triton-sum-fixed-tree` fixes the order with an adjacent-pair tree (`rl_engine/backends/shared/triton/pair_tree.py`). It also launches the GRPO group kernel with FP fusion off. Without that, a group's advantages change bytes with the largest group in the batch: on main, 202 of 4,000 group/neighbour pairs change.

On B200 the branch gives 0 of 61 differing digests and 0 of 4,000 changed pairs, error against FP64 is unchanged, and no test fails that does not also fail on main. H100 is needed for three reasons:

- the lowering, and so the bytes, differ between SM90 and SM100;
- `batch_invariant_logp`'s SM90 TMA op only builds and runs on Hopper, and its backward runs this branch's Triton kernel;
- the SM90 tests skip on B200.

## Code

| Worktree | Head | Venv |
|---|---|---|
| `WB7` | upstream main `ea0528a8762eeac6341f072401c0681bbc605f3e` | `V` (torch 2.13, Triton 3.7.1) |
| `WH7` | fork `fix/triton-sum-fixed-tree` `c0f48e085a9f05c04be6fdc8b5387585fbd179d8` | `V` |
| `WB8` | upstream main `ea0528a8762eeac6341f072401c0681bbc605f3e` | `VO` (torch 2.14, Triton 3.8.0) |
| `WH8` | fork `fix/triton-sum-fixed-tree` `c0f48e085a9f05c04be6fdc8b5387585fbd179d8` | `VO` |

```bash
cd <REPO>
git fetch https://github.com/RL-Align/RL-Kernel.git ea0528a8762eeac6341f072401c0681bbc605f3e
git fetch https://github.com/fusheng-ji/RL-Kernel.git fix/triton-sum-fixed-tree
git rev-parse FETCH_HEAD     # must be c0f48e085a9f05c04be6fdc8b5387585fbd179d8
for w in <WB7> <WB8>; do git worktree add --detach $w ea0528a8762eeac6341f072401c0681bbc605f3e; done
for w in <WH7> <WH8>; do git worktree add --detach $w c0f48e085a9f05c04be6fdc8b5387585fbd179d8; done
```

Four clean, detached worktrees. Change no file. Stage `build` compiles `_C` in `WB8` and `WH8` only, with `VO` and `KERNEL_ALIGN_FORCE_SM90=1`. That gives the SM90 TMA kernels and the deterministic collective that one TP test needs. Build on the allocated H100 node, because the build targets the visible GPU. `WB7` and `WH7` stay unbuilt, as on B200: a `_C` built for torch 2.14 must not be imported by torch 2.13.

## Environment

| `p4.sh` variable | What | From |
|---|---|---|
| `V` | Diffusers `875373ac` venv (torch 2.13, Triton 3.7.1) | T13-a |
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, Triton 3.8.0) | T13-b |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `WB7`, `WH7`, `WB8`, `WH8` | the four worktrees above | this task |
| `OUT` | `<OUT>/P4` | this task |
| `THIS_DIR` | this folder | this task |

Install nothing. **Never set `PYTORCH_CUDA_ALLOC_CONF`**; `p4.sh` unsets it. Leave `FORCE_SM90` unset; it defaults to 1, and 0 is only for a dry run off Hopper.

## Hardware and time

**One node with 4 idle H100**, exclusive.

| Stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| `build` | `_C` in `WB8` | `_C` in `WH8` | | |
| `probe` | `WB7` | `WH7` | `WB8` | `WH8` |
| `sweep` | six GRPO sweeps, one after another | | | |
| `test` | each worktree's tests in turn, 4 GPUs each (the TP=4 cases need 4) | (same) | (same) | (same) |
| `summary` | CPU | | | |

**Time:** 37 min on B200 (`reference/b200/phases.txt`): build 2 min, probes and sweeps 3 min, tests 33 min. The SM90 build adds a few minutes on H100. Ask for `--time=02:00:00`. Budget: one node, 2 hours, 8 GPU-hours.

## Commands

```bash
export WB7=<WB7> WH7=<WH7> WB8=<WB8> WH8=<WH8> V=<V> VO=<VO> CUDA13=<CUDA13>
export OUT=<OUT>/P4 THIS_DIR=<THIS_DIR>
mkdir -p $OUT
bash $THIS_DIR/p4.sh > $OUT/P4.log 2>&1
```

To resume, run only the remaining stages, for example `STAGES="test summary" bash $THIS_DIR/p4.sh`. The stages are `build probe sweep test summary`.

## Expected

The B200 dry run is in `reference/b200/`.

- **Build.** `exits.txt` has `build-b8 exit=0` and `build-h8 exit=0`. `env.txt` has four lines; on H100, `b8` and `h8` read `cc 9.0 ext True sm90 True`, and `b7` and `h7` read `ext False`.
- **Exits.** `probe-*`, `sweep-*` and `summary` end `exit=0`. `pytest-*` may end `exit=1` when a test fails in both trees (see below).
- **Gates** (`summary.json`, `gates`; `ok` is true when all hold):
  - `same_bytes_across_tritons`: at the head, no digest differs between Triton 3.7.1 and 3.8.0 (`head_differs_across_tritons` is empty). `base_differs_across_tritons` lists main's differences and is reported only: 26 on B200;
  - `inputs_equal`: every probe drew the same inputs;
  - `grpo_batch_independent`: `sweeps` has `n_differ` 0 for `head-371` and `head-380`. Reported only: `base-*-fusion-on` (202 of 4,000 on B200) and `base-*-fusion-off` (0 on B200);
  - `no_new_test_failures`: in each venv, every test that fails at the head also fails at main (`tests.h7.new_failures` and `tests.h8.new_failures` are empty);
  - `new_tests_pass`: the head's new tests (`test_pair_tree.py` and `test_triton_group_advantages_do_not_depend_on_the_other_groups`) ran and passed in both venvs;
  - `sm90_tests_ran`, H100 only: `TestCudaSM90Correctness`, the SM90 TMA `batch_invariant_logp` op, ran at the head in `VO` and none of it failed.
- **Reported, not gates:**
  - `error_vs_fp64` and `error_head_over_base_max`. On B200 the head's error is the same order as main's; the largest head/base ratio is 1.21;
  - `time_head_over_base`. On B200 the cost is in two FP32 kernels under Triton 3.7.1 (`ratio_kl` and `batch_invariant_logp`, about 1.4x on a 0.13 ms call); under Triton 3.8.0 every case is within 1.14x;
  - the failures both trees share. On B200, in both venvs: `test_registry_dispatches_rms_norm` and `TestSingleRank::test_dispatch_resolves_this_backend`, which also fail on main.

**TP tests can time out.** The tests that start their own TP workers fail with `Failed: timed out waiting for ... workers` when a worker is slow to start. On B200 that happened once in each of main's two runs, and never at the head. If a head test fails that way, rerun its file alone once in the same worktree and venv, and send both outputs:

```bash
cd <WH8> && CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=<WH8> $VO/bin/python -m pytest -q -p no:cacheprovider -rfs <test file> > $OUT/rerun-h8.txt 2>&1
```

If a gate fails, that is the finding. Send the results as they are.

## Sending results back

Add `results/P4/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `P4.log`;
- `exits.txt`, `env.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv` and `nvidia-smi.txt`;
- `build-*.log`;
- `probe-*.json`, `probe-*.log` and the four comparison files `*-vs-*.txt`;
- `sweep-*.json` and `sweep-*.log`;
- `pytest-*.txt` and `junit-*.xml`;
- `summary.json` and `summary.log`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs, tracebacks and JUnit files included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
