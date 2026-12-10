# H100 handoff: Vidu S3 rows 18-20 with real weights (RFC #1015), 2026-12-10

## Why

Rows 18-20 of RFC RL-Align/RL-Kernel#1015 are the Vidu S3 Pro MoE: the sigmoid top-8 router
(18), the route plan and combine (19), and the grouped GELU GEMM (20). Their gate scripts have a
real-weight cell, `real_block1`: block-1 experts on block-1 inputs produced by golden blocks 0-1 on
the released Avatar Pro weights. The first H100 round (handoff `vs3-rfc1015-20261208`) ran the gates
without weights, so `real_block1` was skipped there (30 / 23 / 17 checks). On B200 with weights the
gates run 36 / 24 / 18 checks, all true.

This handoff runs the three gates with `--checkpoint`, so H100 covers the real-weight cells too.
The gates also rerun their synthetic checks.

Dry run on 1 B200 from a fresh checkout of this commit, with these scripts: w0 verified the four
files; w1 PASS 18/18 (gates 13 / 12 / 22 s; 36 / 24 / 18 checks, all true); `collect.py` left no
path, host or digest; a `<WEIGHTS>` inside `OUT` was refused (exit 2).

**Code:** `<RLK>` = RL-Kernel at this README's commit, on the head `ac35654bb` of PR
RL-Align/RL-Kernel#1051 (rows 18-20). The gates are `benchmarks/vidu_s3/row{18,19,20}_gate.py`.

**Scripts:** use only `h100-handoff/vs3-moe-weights-20261210/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

**Environment:** the same H100 RL-Kernel env as round 1 (torch 2.13.0+cu130, Triton 3.7.1),
with `python` and `ninja` on `PATH`. Install nothing.

**Weights:** `fetch.py` downloads four files of the public, ungated Hugging Face repo
`GensPI/Vidu-S3` at revision `7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6`:
`avatar-pro/backbone/bf16/{config.json, model.safetensors.index.json, model-00001-of-00056.safetensors, model-00002-of-00056.safetensors}`
(12.7 GB; blocks 0-1 and the embeddings sit in shards 1-2). Every file is checked against a pinned
SHA-256. Put them in a directory `<WEIGHTS>` on storage the compute node can read, **outside the
checkout and outside `OUT`** (`stage.sh` refuses otherwise). The weights are licensed by their
publisher: never commit, copy into results, or share them. Delete `<WEIGHTS>` after w1 is
collected and say so in the reply. If the row 14 handoff's `<WEIGHTS>` (Avatar Mini) still exists,
it is not needed here.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **w0** | download + verify the 4 files into `<WEIGHTS>` (needs HTTPS to huggingface.co) | any node with network, no GPU | 45 min |
| **w1** | verify the files again, build `_C` for sm_90, env check, row 18/19/20 gates with `--checkpoint <WEIGHTS>` | 1 H100 | 20 min |

w0 can run on a login or transfer node if compute nodes have no network; w1 does not touch the
network (`HF_HUB_OFFLINE=1`). If w0 cannot reach huggingface.co (exit 6), stop and report it.
If a stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun
with other settings.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-moe-weights-20261210/scripts/stage.sh w0
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-moe-weights-20261210/scripts/stage.sh w1
```

`VS3_LOCAL_TMP=<node-local dir>` sets where w1 puts its per-run temp files and Triton and Inductor
caches (default `/tmp`). `GPUS=<id>` picks the GPU (default 0).

Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage, 4 run dir exists (use a new
`TAG`), 96 GPU busy. `fetch.py` inside w0: 5 hash/size mismatch, 6 download failed.

## What passes

`check.py` writes `verdict.txt`, one PASS/FAIL line per check and a final `VERDICT`.

- **w0:** fetch rc 0 and all four SHA-256 match.
- **w1:** verify and build rc 0; `_C` built in this checkout; for each of rows 18, 19, 20: rc 0,
  `pass` true, `real_block1` ran (not `skipped: no checkpoint`), every boolean check in the JSON
  true, and 36 / 24 / 18 boolean checks, of which 6 / 1 / 1 are real-weight checks, as on B200.

Every comparison inside the gates is H100 against H100 (kernel vs golden on the same GPU).
`reference/b200-reference.json` holds B200 counts for coverage only; never compare H100 values
with B200 values.

## Collect and reply

```bash
RLK=<RLK> OUT=<OUT> VS3_WEIGHTS=<WEIGHTS> python <RLK>/h100-handoff/vs3-moe-weights-20261210/scripts/collect.py <OUT>/w0-r1 <RESULTS>/results/w0-r1
RLK=<RLK> OUT=<OUT> VS3_WEIGHTS=<WEIGHTS> python <RLK>/h100-handoff/vs3-moe-weights-20261210/scripts/collect.py <OUT>/w1-r1 <RESULTS>/results/w1-r1
```

`collect.py` masks the checkout, run, output, weights, env and home paths, GPU UUIDs, PCI ids and
private IPv4 addresses, and refuses any file that still holds a host, user, job, node, home or
weights-dir value. Real-weight results leave with statistics and pass/fail only: it masks any hex
digest under `real_block1` and on any log line naming `real` (the gates write none; this is a
guard). Exit 3 means it refused a file: fix nothing by hand, report it.

Commit `<RESULTS>/results/` as one commit on a new branch `handoff/h100-vs3-moe-weights-results-20261210`
from this handoff commit and push it. Reply with: the results branch and SHA, both `VERDICT` lines,
the three `row… rc=… seconds=…` lines, `env.txt`, and confirmation that `<WEIGHTS>` was deleted.

## Rules

- Clean tree before and after (`stage.sh` records both). GPU idle at start. Install nothing.
- No NCCL variables (single GPU).
- Triton and Inductor caches and temp files node-local and unique per run (`stage.sh` does this).
- No paths, hostnames, user names, job ids, node names or IPs in anything committed; `collect.py`
  checks this.
- No weights and no tensors from the real-weight cells in anything committed.
