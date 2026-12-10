# H100 handoff P4c: #1067's launch-path fix `2e7cb5e8d` on one H100 (2026-12-10)

## Why

#1067 (`fix/triton-sum-fixed-tree`, into `main`) replaces `tl.sum` in six shared Triton kernels with a fixed adjacent-pair tree. P4 ran its head `c0f48e085` on H100 and was green. P4b then showed a small, real cost there: under Triton 3.8.0, `c0f48e085` was 5–7% slower than `main` at every RMSNorm shape, in all 7 rounds. The kernels were not the cause. At these sizes a call is launch time, and the pair-tree helpers read a module-level `tl.constexpr`, which Triton records as a global and checks on every launch.

`2e7cb5e8d`, the head of #1067, makes the loop bound a literal. On B200 it removes the cost (RMSNorm launch time 0.96–1.01x of `main`), its outputs equal `c0f48e085`'s in every probe digest under both Tritons, and it compiles to the same SASS for sm_90 and sm_100. H100 has not run it. P4c does three things on one H100:

1. runs the pair-tree tests at `2e7cb5e8d`, including the new CPU test that no kernel records a global constexpr;
2. checks that `2e7cb5e8d` gives the same bytes as `c0f48e085` on H100;
3. times RMSNorm at `main`, `c0f48e085` and `2e7cb5e8d` with P4b's method: each tree alone, CUDA-event time of 500 back-to-back launches and host time, 7 rounds, two interleaved passes.

## Code

Three clean, detached, **unbuilt** worktrees of RL-Kernel. Nothing to compile: the kernels are Triton, and P4's unbuilt trees ran the same scripts.

```bash
git -C <clone> fetch origin fix/triton-sum-fixed-tree
git -C <clone> worktree add --detach <WM> ea0528a8762eeac6341f072401c0681bbc605f3e   # main, P4's base
git -C <clone> worktree add --detach <WC> c0f48e085a9f05c04be6fdc8b5387585fbd179d8   # P4's head
git -C <clone> worktree add --detach <WN> 2e7cb5e8d022082bb5caad2d1b3613dd21721b1a   # #1067's head
```

`p4c.sh` also uses P4's `sum_probe.py` (`../rlk-triton-sum-20261208/`) and P4b's `rms_time.py` (`../rlk-triton-sum-p4b-20261209/`) from this handoff branch. Data and build dependencies: none.

## Environment

| Variable | What |
|---|---|
| `WM`, `WC`, `WN` | the three worktrees above |
| `V` | P4's Triton 3.7.1 venv (torch 2.13) |
| `VO` | P4's Triton 3.8.0 venv (torch 2.14) |
| `THIS_DIR` | this folder |
| `OUT` | `<OUT>/P4c` |
| `GPU` | optional, the GPU index to use (default 0) |

Do not set `PYTORCH_CUDA_ALLOC_CONF`. The script uses a fresh Triton cache per tree and venv, in a temporary folder it removes at the end.

## Hardware and time

One H100. Timing is launch-bound, so the GPU should not be shared with another job while P4c runs, but the node can be. On B200 the whole script took 499 s (most of it the two test runs). Ask for `--time=00:30:00`.

## Commands

```bash
export WM=<WM> WC=<WC> WN=<WN> V=<V> VO=<VO> OUT=<OUT>/P4c THIS_DIR=<THIS_DIR>
mkdir -p $OUT
bash $THIS_DIR/p4c.sh > $OUT/P4c.log 2>&1
```

## Expected

`summary.json` has `ok` true when every gate holds. B200 values are in `reference/b200/`.

- **Trees.** `trees.txt`: `m`, `c`, `n` at the three commits above, each `dirty=0 built=0`. `versions.txt`: `7` torch 2.13 / Triton 3.7.1, `8` torch 2.14 / Triton 3.8.0.
- **Exits.** Every line of `exits.txt` reads `exit=0`.
- **Gate: tests.** `test-n7.txt` and `test-n8.txt` show only passes (B200: 38 passed in each venv).
- **Gate: bytes.** In each venv, every digest of `probe-n*.json` equals `probe-c*.json`'s (58 of 58 on B200), with no case error.
- **Reported, not a gate: time.** `summary.json` `reported.ratio` gives `c/m` and `n/m` per RMSNorm case, GPU-event and host time, mean of the two passes. P4b on this H100 class: `c/m` 1.05–1.07x under Triton 3.8.0. The fix works on H100 if `n/m` is about 1.00 where `c/m` was above 1.04. If `n/m` stays at `c/m`, that is a finding: send it as it is. B200 dry run, mean of two passes: `c/m` 1.00–1.07x, `n/m` 0.96–1.03x.

A failing test, a byte difference or an out-of-memory error is a finding, not something to retry: send it with its log.

## Sending results back

Add `results/P4c/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include `P4c.log`, `exits.txt`, `trees.txt`, `gpus.txt`, `versions.txt`, `summary.json`, `summary.log`, and every `test-*`, `probe-*` and `time*-*` `.json`, `.txt` and `.log`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id, environment name or absolute path in any file. Check that every JSON still parses. Push only that branch. No PR, no comment.
