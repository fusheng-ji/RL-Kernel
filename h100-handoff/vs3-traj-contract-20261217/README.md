# H100 handoff: shared trajectory contract on the full Vidu S3 Avatar-Mini (RFC #1015), 2026-12-17

## Why

A shared denoising-trajectory contract (`rl_engine/contracts/trajectory/`) replaces the per-model recorders. The H3
side ran on B200 and H100 already. This run is the Vidu S3 side on H100.

`tools/validation/models/vidu_s3_trajectory_contract.py` runs the block-causal streaming sampler on the **whole**
released Avatar-Mini BF16 backbone (24 blocks), with the session of the row 53 gate: the head, then 9 body chunks of
3 Euler evaluations (27 contract steps), grid 3x4, a prompt change at chunk 4, a reference change at chunk 7, and
cache eviction. Two arms: `golden` (eager attention) and `strict` (FA4 joint attention, Self-Replay).

For each arm it checks with the shared contract:
- **repeat:** a same-process re-capture is bitwise equal.
- **train/rollout:** the training path (grad on the gradient-probe weights, detached cache commits, Self-Replay
  attention) is bitwise equal to the no-grad rollout, in both replay modes:
  - **forced:** each step gets the rollout's state and cache history;
  - **free-running:** errors propagate.
- **three negative controls**, which must be caught:
  - one BF16 ulp on one velocity element at step 13;
  - a changed timestep;
  - a changed noise seed.
- **rollout equivalence:** every velocity, latent and noise draw equals what `streaming.rollout` itself records.
- **fresh process:** a re-capture in a new process has the same artifact hash.

**What it is not:** the weights are the released ones, but the conditioning inputs are seeded random tensors. It
says nothing about the text, audio and VAE front ends or image quality, and it covers Avatar-Mini only.

**Code.** `<RLK>` is RL-Kernel at this handoff's own commit. Its parents are:
- `4ce489606` and `3621291a2`: the live adapter and the tool;
- `8f62c7af8`: the shared contract;
- `ab30ab3f8`: the row 53 gate, which is already on the fork.

**Scripts.** Use only `h100-handoff/vs3-traj-contract-20261217/scripts/{stage.sh, fetch.py, check.py, collect.py}`.
`fetch.py` and `collect.py` are the row 53 handoff's.

**Environment.** The H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with `python` on
`PATH`. Install nothing; `_C` is not needed.

## Needs

* **1 idle H100, 80 GB** (compute capability 9.0; any other GPU exits 97). The B200 peak was 42.7 GiB.
* **Weights, 38 GB, public, no token.** These are the files of the row 53 handoff: `GensPI/Vidu-S3` at revision
  `7c4b7ba85b3d`, `avatar-mini/backbone/bf16/*`. If they are still on disk, point `WEIGHTS_DIR` at their root and
  skip `w0`; `c0` re-verifies them by size and SHA-256. Otherwise `w0` downloads them over HTTPS: about 40 GB of
  free disk, no GPU. `<WEIGHTS_DIR>` stays outside the checkout and outside `OUT` and is **not** collected.

## Stages

| Stage | What | Hardware | Expected | Cap |
|---|---|---|---|---|
| **w0** | download + verify the 38 GB (skip if on disk) | any node with network and 40 GB disk | 10-30 min | 90 min |
| **c0** | verify the weights, pytest (2 CPU files), the contract run, the fresh-process run | 1 H100 | about 5 min (B200: verify 2-3 min, contract 60 s, fresh 30 s) | 30 min |

If a stage hits its cap, stop it, keep the logs and report it as not finished. An out-of-memory error is a finding:
keep the log and change nothing.

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-vs3-traj-contract-20261217
git worktree add --detach <RLK> FETCH_HEAD
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/vs3-traj-contract-20261217/scripts/stage.sh w0   # only if needed
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/vs3-traj-contract-20261217/scripts/stage.sh c0
```

- `GPUS=<id>` picks the GPU by `nvidia-smi` index (default 0).
- `VS3_LOCAL_TMP=<node-local dir>` sets the temp and Triton cache location (default `/tmp`).
- The verdict, as `GATE ...` lines and `STAGE c0 PASS|FAIL`, is written to `<OUT>/c0-<TAG>/verdict.txt`.

## Pass gate

`STAGE c0 PASS` requires:
- the weights verify and the tests pass (at least 14);
- both runs exit 0 on compute capability 9.0, with 24 of 24 blocks loaded and nothing NOT RUN.

For **each** arm:
- the repeat and both training replays have 0 of 54 tensors different and no cache rebuild;
- the perturbation is caught at step 13 on the velocity;
- the timestep and seed changes are input mismatches;
- all 27 steps and 9 noise draws equal `streaming.rollout`;
- the fresh-process hash is equal.

These are `NOTE` lines, never gated:
- capture seconds;
- peak memory;
- the strict-vs-golden metrics.

H100 trajectories are not expected to equal the B200 ones byte for byte.

A gate that fails on H100 but passes on B200 is a finding: keep the logs and change nothing.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/vs3-traj-contract-20261217/scripts/collect.py <OUT>/c0-<TAG> <RESULTS>/c0-<TAG>
```

Commit `<RESULTS>` on the results branch `handoff/h100-vs3-traj-contract-results-20261217`: one commit, signed off, no
AI attribution lines.

`collect.py`:
- copies only `.json`, `.log` and `.txt`;
- skips `private/`, which holds the trajectory artifacts: weight-derived digests and tensors;
- replaces paths with placeholders;
- masks host lines, GPU UUIDs, PCI ids and private IPs;
- refuses any file that still holds a value of `<run>/.private`.

If it prints `REFUSED`, fix nothing by hand: report which file.

## B200 reference

From `reference/b200-reference.json` (1 B200, torch 2.13.0+cu130, code `4ce489606`):
- **Gates:** every gate passes; 14 tests.
- **Repeat and replays:** 0 of 54 tensors differ in the repeat and in both training replays of both arms.
- **Negative controls:** caught at step 13 / solver / draws.
- **Rollout equivalence:** 27 of 27 steps and 9 of 9 noise draws.
- **Fresh process:** the hash is equal.
- **Timing and memory:** capture 2.54 s (golden) and 3.85 s (strict); peak 42.7 GiB.
- **Strict vs golden:** step-0 velocity rel-L2 0.024, state max 0.087.

A dry run of `c0` from a fresh clone of this commit on B200 (`VS3_DRY_RUN=1` only lifts the compute-capability
refusal; `check.py` then fails its `sm90` gate on purpose) is recorded in the message with this branch's SHA.
