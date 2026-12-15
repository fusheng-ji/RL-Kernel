# H100 handoff: Vidu S3 rows 30 and 37 (RFC #1015), 2026-12-15

## Why

RFC RL-Align/RL-Kernel#1015 (Vidu S3). Row 30 (T5Gemma caption contract, PR #1167) and row 37
(quantized-collectives audit arm, PR #1164) have B200 results and no H100 run. This round runs each PR
at its **public head** on H100 and compares counts, gates and byte accounting with the B200 results.

**Code:** `<RLK>` is a checkout of this branch. It only supplies the scripts. Each stage exports one PR head
(`git archive` of a pinned commit, fetched from the public fork if absent) into a node-local directory,
builds `_C` for sm_90 there and runs from it, so the checkout is never edited:

| Stage | PR | Pinned head |
|---|---|---|
| `r30` | #1167 `feat/vidu-s3-row30-t5gemma-caption` | `8232936a57b8c8db5defffbc6b5ba8c1624fe2ad` |
| `r37` | #1164 `feat/vidu-s3-row37-qcoll` | `a3d9b51b82a084eec90bae93453752094bd33aeb` |

**Environment:** the same H100 RL-Kernel env as the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1,
`transformers` as in that env), `python` and `ninja` on `PATH`. Install nothing. No weights, no network
(only a git fetch if a pinned commit is missing: exit 7 if that fails).

Dry run on B200 (2 GPUs, one job, from a fresh checkout of the scripts commit `61a3ff9c8`): `r30` PASS
(20 tests, 171 digest keys identical across two processes, 4 projection cases, 7 cache checks, all counts equal to
the B200 reference), `r37` PASS at world 2 (8 tests, 6 gates, TP 1 and 2 collective calls and payload bytes equal to
the B200 reference); `collect.py` exit 0 on both with no path, host, job id, private IP or GPU UUID left.

## Stages

| Stage | What | Hardware | Cap |
|---|---|---|---|
| `r30` | build; `test_vs3_t5gemma_caption.py`; the row 30 gate in two separate processes (tiny random-weight T5Gemma-config encoder: placement invariance of SDPA / SDPA-math / eager, determinism, 3584 -> 4096 projection against float64, caption-state cache with the row 13 caption KV cache); digest compare | 1 H100 | 30 min |
| `r37` | build; CPU pytest (8 tests); the audit in two separate processes, one rank per GPU, `--tp 1,2`: strict TP block vs `qkv_int8` / `moe_fused` arms, bytes, collective counts, drift | 2 H100 on one node (TP 1 and 2); 1 H100 gives TP 1 only | 30 min |

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh r30
RLK=<RLK> OUT=<OUT> TAG=r1 GPUS=0,1 bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh r37
```

`GPUS=<ids>` picks GPUs by `nvidia-smi` index (default `0` for `r30`, `0,1` for `r37`); only those must
be idle. If only one GPU is free, run `r37` with `GPUS=0` (TP 1 only) and say so. `VS3_LOCAL_TMP=<node-local dir>`
sets where the exported source, temp files and Triton / Inductor caches go (default `/tmp`). `r30` and `r37`
can run at the same time on different GPUs. Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage,
4 run dir exists (use a new `TAG`), 7 PR commit not available, 96 GPUs busy or missing.

## What passes

`check.py` prints `STAGE <s> PASS|FAIL`. `r30`: build, pytest, both gate processes `pass`, the two processes give
identical digests, the random projection is within tolerance and deterministic, all caption-cache checks true.
`r37`: build, pytest, both processes `gated_pass` and `reproducible`, the two processes give the same report
digest. Counts (pytest, digest keys, projection cases, cache checks, row 37 collective calls and payload
bytes per TP, layer and arm) are compared with `reference/b200-reference.json`; a different count is a
FINDING, not a pass. H100 digests are never compared with B200 digests, and the drift numbers (row 37) and
the encoder placement-invariance counts (row 30, which SDPA path is byte-invariant) are reported next to the B200
values, not gated: they are measurements of the H100 kernels.

## Not covered on H100

- **Row 30 real T5Gemma 9B encoder arm: B200 only** (about 18 GB of gated weights; not staged on the H100 side).
  The pipeline-parallel (4-device) and tensor-parallel encoder splits are not covered anywhere.
- **Row 30 real `y_proj` of the Avatar Mini / Pro checkpoints: B200 only** (needs the Vidu S3 checkpoint).
  The H100 run checks the 3584 -> 4096 projection with random weights.
- **Row 37 TP 4 and TP 8** are not covered on H100 (2 GPUs: TP 1 and 2; with 1 GPU, TP 1 only). B200 covered TP 1, 2, 4.
  Row 37 is an audit arm and reports nothing bitwise.

## Collect and reply

```bash
python <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/collect.py <OUT>/r30-<TAG> <RESULTS>/r30-<TAG>
python <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/collect.py <OUT>/r37-<TAG> <RESULTS>/r37-<TAG>
```

Run it with the same `RLK` and `OUT` in the environment. It copies JSON, logs and text files, masks paths,
GPU UUIDs, PCI ids and private IPs, and refuses any file that still holds a host, user or job id (exit 3: fix and
rerun, do not copy by hand). Push the results as one commit on branch `handoff/h100-vs3-rows-30-37-results-20261215`,
on top of this branch's commit, and send back: that commit SHA, the two `STAGE ... PASS|FAIL` lines, the
GPUs used (and the TP sizes run), and the driver version.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
