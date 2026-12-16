# H100 handoff: Vidu S3 rows 41 `replay_provider` and 44 `update_sync` (RFC #1015), 2026-12-16

## Why

RFC RL-Align/RL-Kernel#1015 (Vidu S3). Rows 41 (training-side window replay provider, PR #1178) and 44 (effective LoRA
update and adapter sync loop, PR #1179) have B200 results and no H100 run. This round runs the **public head of
#1179** (it carries #1178, the row 29 LoRA contract #1170 and the row 05 profile #1175 below it) on one H100 and
compares counts, gated check names and structural lists with the B200 result.

**Code:** `<RLK>` is a checkout of this branch. It only supplies the scripts. The stage exports one PR head
(`git archive` of a pinned commit, fetched from the public fork if absent) into a node-local directory, builds
`_C` there for the visible arch (sm_90) and runs from it, so the checkout is never edited.

| Stage | PR | Pinned head |
|---|---|---|
| `r4144` | #1179 `feat/vidu-s3-row44-update-sync` (on #1178 `feat/vidu-s3-row41-replay-provider`) | `b414552defc9bb2174fa7be8bb1512c128ab9104` |

**Environment:** the same H100 RL-Kernel env as the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1), `python`
and `ninja` on `PATH`. Install nothing. **No weights, no token, no network:** both gates use tiny Avatar-Mini and
Avatar-Pro fixtures with random weights and a random adapter and read no released tensor. The only network use is a
git fetch if the pinned commit is missing (exit 7 if that fails). **Hardware: one idle H100** (the LoRA contract runs
Triton kernels, so a GPU is required; no multi-GPU path is exercised).

## What runs

| Step | What | B200 time |
|---|---|---|
| build | `setup.py build_ext --inplace` in the node-local export | 130 s |
| pytest | LoRA contract, profile, replay provider and update loop test files (36 tests); `OMP_NUM_THREADS=1` is exported (row 45 round 1 failed CPU-fixture tests at the default thread count on the H100 host) | 13 s |
| `g41_p1`, `g41_p2` | `benchmarks/vidu_s3/row41_replay_provider_gate.py` in two separate processes: strict window replay equals rollout bitwise, gradients finite and nonzero on every video-stream LoRA target, base weights frozen, velocities and adapter gradients repeat bitwise, update changes the replay, performance profiles and Sage attention refused; 22 gated checks | 13 s, 11 s |
| `g44n10_p1`, `g44n10_p2` | `benchmarks/vidu_s3/row44_update_sync_gate.py`, 10 steps, two separate processes: replay equals rollout before every update and after every sync, sync in place (pointers stable), at least three effective updates, loss finite and decreasing, run repeats bitwise, an unsynced engine is refused; 16 gated checks | 26 s, 27 s |
| `g44n100` | the same gate at 100 steps (`ROW44_STEPS=100`) | 182 s |

Whole stage on B200: about 7 minutes including the build. **Time cap: 30 min** (B200 time with margin for the cold
Triton compile on sm_90 and a slower card).

Dry run on B200 (1 GPU, one job, from a job-local clone of this branch): `STAGE r4144 PASS`: 36 tests, every gate
22/22 or 16/16, equal digests between the two processes of the row 41 and the 10-step row 44 gates, every
count equal to the B200 reference. `collect.py` exit 0, no path, host, job id, GPU UUID or private IP left.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 bash <RLK>/h100-handoff/vs3-rows-41-44-20261216/scripts/stage.sh r4144
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default `0`); only that GPU must be idle.
`VS3_LOCAL_TMP=<node-local dir>` sets where the exported source, temp files and Triton / Inductor caches go
(default `/tmp`). Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage, 4 run dir exists (use a
new `TAG`), 7 PR commit not available, 96 GPU busy or missing.

## What passes

`check.py` prints `STAGE r4144 PASS|FAIL`: build and pytest pass with no failure; every gate process passes with all
its gated checks; the two processes of the row 41 gate and of the 10-step row 44 gate give the same digests (the
100-step gate repeats inside itself). Pytest counts, gated check names and counts, digest keys and the row 41 list
of targets without gradient (the last block's audio outputs, plus the layer-0 caption stream on Pro) are compared
with `reference/b200-reference.json`; a different one is a FINDING, not a pass. **H100 digests, losses and timings
are never compared with B200**: only the H100 processes are compared with each other.

## Not covered on H100

- Real Vidu weights and any real adapter checkpoint: not read on any GPU. Both rows are synthetic-weight only.
- The loss is a stand-in (a fixed random projection of the window velocities); the loss belongs to the training
  framework, not the provider.
- One card only: no TP/PP/CP and no multi-node. Rows 55 and 46 (released engine, four ranks, 114 GB of weights, a token
  for the gated text encoder) are not part of this package.

## Collect and reply

```bash
RLK=<RLK> OUT=<OUT> python <RLK>/h100-handoff/vs3-rows-41-44-20261216/scripts/collect.py <OUT>/r4144-<TAG> <RESULTS>/r4144-<TAG>
```

It copies JSON, logs and text files, masks paths, GPU UUIDs, PCI ids and private IPs, and refuses any file that
still holds a host, user or job id (exit 3: fix and rerun, do not copy by hand). Push the results as one commit on
branch `handoff/h100-vs3-rows-41-44-results-20261216`, on top of this branch's commit, and send back: that commit SHA,
the `STAGE r4144 PASS|FAIL` line, the GPU model, the driver version and the per-step seconds from `rc.txt`.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
- `scripts/make_reference.py` rebuilds the reference from a B200 run of this package; it is not part of the H100 run.
