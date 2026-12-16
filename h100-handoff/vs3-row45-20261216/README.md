# H100 handoff: Vidu S3 row 45 `long_stream_drift` (RFC #1015), 2026-12-16

## Why

RFC RL-Align/RL-Kernel#1015 (Vidu S3). Row 45 (long-stream drift gate, PR #1174) has a B200 result and no H100 run.
This round runs the PR at its **public head** on one H100 and compares counts, gates, first differing chunks,
eviction counts and replay-window pass counts with the B200 result.

**Code:** `<RLK>` is a checkout of this branch. It only supplies the scripts. The stage exports one PR head
(`git archive` of a pinned commit, fetched from the public fork if absent) into a node-local directory, builds
`_C` there for the visible arch (sm_90) and runs from it, so the checkout is never edited.

| Stage | PR | Pinned head |
|---|---|---|
| `r45` | #1174 `feat/vidu-s3-row45-long-stream` | `38217db87edf6a7f508c01266dc8b95dd500bb2d` |

**Environment:** the same H100 RL-Kernel env as the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1), `python`
and `ninja` on `PATH`. Install nothing. **No weights and no network:** the gate uses synthetic random block
weights (released Avatar Mini geometry, 4096 hidden, and a tiny Avatar Pro) and reads no released tensor. The
only network use is a git fetch if the pinned commit is missing (exit 7 if that fails).

## What runs

| Step | What | B200 time |
|---|---|---|
| build | `setup.py build_ext --inplace` in the node-local export | 121 s |
| pytest | `tests/models/vidu_s3/test_vs3_row45_long_stream.py` (22 tests) | 53 s |
| gate, process 1 and 2 | `benchmarks/vidu_s3/long_stream_drift_gate.py`: 104 body chunks (105 with the head), sink + rolling window cycling, prompt updates at chunks 30 / 71, reference updates at 50 / 90; streaming rollout vs windowed replay (13 windows of 8, prefix KV recomputed); fixtures `avatar-mini-released` and `avatar-pro-tiny`; arms `strict` (FA4 joint attention) and `golden` (eager); report-only arms that must differ (reordered fp32 accumulation, cache window one chunk short, eager instead of FA4); cache-rebuild checks; digest over all ledgers | 234 s and 236 s |

Whole stage on B200: about 12 min including the build. **Hardware: 1 idle H100. Time cap: 45 min**
(B200 time with margin for the cold FA4 / CUTLASS JIT compile on sm_90 and a slower card).

Dry run on B200 (1 GPU, one job, from a job-local clone of this branch): `STAGE r45 PASS`: 22 tests, gate in two
separate processes (240 s and 241 s) with equal digests, 104/104 chunks bitwise equal and 13/13 replay windows in
every fixture and arm, 98 evictions, all report-only arms differ, cache rebuilds at the expected chunks (Pro caption
0/30/71, reference 0/50/90); every count equal to the B200 reference. `collect.py` exit 0, no path, host, job id,
GPU UUID or private IP left.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 bash <RLK>/h100-handoff/vs3-row45-20261216/scripts/stage.sh r45
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default `0`); only that GPU must be idle.
`VS3_LOCAL_TMP=<node-local dir>` sets where the exported source, temp files and Triton / Inductor caches go
(default `/tmp`). Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage, 4 run dir exists (use a
new `TAG`), 7 PR commit not available, 96 GPU busy or missing.

## What passes

`check.py` prints `STAGE r45 PASS|FAIL`: build and pytest pass; both gate processes `pass`; in every fixture
and arm all 104 chunks are bitwise equal (first differing chunk `None`), all 13 replay windows pass and the
eviction count follows the rule; every cache-rebuild check holds (caption / reference rebuilt only at the update
chunks, fresh-session replay equal, the update takes effect at its chunk); every report-only arm differs
(metric is sensitive); the two processes give the same digest. Counts (pytest, chunks, entries, windows, window
pass counts, eviction counts, first differing chunks, rebuild chunks) are compared with
`reference/b200-reference.json`; a different count is a FINDING, not a pass. **H100 digests and drift
magnitudes are never compared with B200**: only the two H100 processes are compared with each other. A
different first differing chunk of a report-only arm is printed next to B200 and counted as a FINDING, not gated.

## Not covered on H100

- Real Vidu weights: not read by this gate on any GPU. The row is synthetic-weight only.
- FA4 on sm_90 is the first run of this gate on that arch. If FA4 is unavailable there, the `strict` arm fails and
  `check.py` says so; the `golden` arm is arch-independent. Nothing is skipped silently.
- One card only: no TP/PP/CP and no multi-node.

## Collect and reply

```bash
RLK=<RLK> OUT=<OUT> python <RLK>/h100-handoff/vs3-row45-20261216/scripts/collect.py <OUT>/r45-<TAG> <RESULTS>/r45-<TAG>
```

It copies JSON, logs and text files, masks paths, GPU UUIDs, PCI ids and private IPs, and refuses any file that
still holds a host, user or job id (exit 3: fix and rerun, do not copy by hand). Push the results as one commit on
branch `handoff/h100-vs3-row45-results-20261216`, on top of this branch's commit, and send back: that commit SHA,
the `STAGE r45 PASS|FAIL` line, the GPU model, the driver version and the per-step seconds from `rc.txt`.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
