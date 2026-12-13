# H100 handoff: Vidu S3 new rows and the combined stack (RFC #1015), 2026-12-12

## Why

RFC RL-Align/RL-Kernel#1015 (Vidu S3): the earlier H100 rounds covered the first 16 rows at their
then-current heads. Since then rows 03, 06, 07, 27, 28 and 39 were added, and the stack has never
run on H100 as one tree. This round runs everything on **one commit on H100**, so each PR (old and
new) gets Hopper evidence next to its Blackwell evidence.

**Code:** `<RLK>` = RL-Kernel at this README's commit. It is the merge of the open PR heads
(#1043-#1055, test-vidu-s3) with the rows 03/06/07, 27/28 and 39 branches (local, not yet PRs).
This commit also merges the rows 48-50 ablation branch (new stage `a1`); if `s0` / `s1` / `s2` of an
earlier commit of this README have not started, use this commit for them too (nothing else changed).

**Scripts:** use only `h100-handoff/vs3-new-rows-20261212/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

**Environment:** the same H100 RL-Kernel env as the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1),
with `python` and `ninja` on `PATH`. Install nothing.

Dry run on 4 B200 from a fresh checkout of the scripts commit (the later README / reference
commit changes no script except the `check.py` reference lookup, re-checked on the same
results): with weights, `w0 s0 s1 s2` all PASS; without weights, `s0 s1` PASS; `collect.py` left no
path, host, job id, private IP or real-weight digest in any collected file.

## Weights (optional, recommended)

`fetch.py` downloads 29 files of the public, ungated Hugging Face repo `GensPI/Vidu-S3` at revision
`7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6`, **76.6 GB**, each checked against a pinned SHA-256:

| What | Size |
|---|---|
| Avatar-Mini BF16, 5 shards | 38.4 GB |
| Editing-Mini BF16, 4 shards | 25.5 GB |
| Avatar-Pro BF16, shards 1-2 (blocks 0-1, embeddings) | 12.7 GB |
| config / index / export manifest of the 4 backbones and 2 refiners | < 1 MB |

Put them in `<WEIGHTS>` on storage the compute node can read, **outside the checkout and outside
`OUT`** (`stage.sh` refuses otherwise). The weights are licensed by their publisher: never commit,
copy into results, or share them. Delete `<WEIGHTS>` after s1 is collected and say so in the reply.
Without them (no network, no space) skip `w0` and leave `VS3_WEIGHTS` unset: rows 03 and 06/07 are
skipped, the other real-weight arms are skipped, and the verdict compares with the no-weights
reference. Say which mode you ran.

## Stages

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **w0** | download + verify the 29 files into `<WEIGHTS>` (HTTPS to huggingface.co, no GPU) | any node with network | 90 min |
| **s0** | build `_C` for sm_90, env check, pytest (`tests/models/vidu_s3`, MoE route plan) | 1 H100 | 30 min |
| **s1** | every single-GPU gate: rows 03, 06/07, 09-20, 26, 27, 28, 39 | 1 H100 | 60 min |
| **a1** | ablation rows 48, 49, 50: each script twice in separate processes (row 48 reads real block 1 when `VS3_WEIGHTS` is set; run it before the weights are deleted, after `s0` on the same checkout) | 1 H100 | 30 min |
| **s2** | WS2 matrix (rows 34-36), TP/EP 1/2/4, layers 0 and 1, strict vs golden | 4 H100 on one node | 30 min |

`s0 s1 s2` do not touch the network (`HF_HUB_OFFLINE=1`). If a stage hits its cap, stop it, keep the
logs and report it as not finished. Do not rerun with other settings. If `w0` cannot reach
huggingface.co (exit 6), stop and report it.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh w0
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh s0
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh s1
RLK=<RLK> OUT=<OUT> TAG=r1 bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh s2
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh a1
```

(s2 needs no weights; leave `VS3_WEIGHTS` unset for it.) `VS3_LOCAL_TMP=<node-local dir>` sets where
s0-s2 put their temp files and Triton / Inductor caches (default `/tmp`). `GPUS=<ids>` picks GPUs by
`nvidia-smi` index; only those must be idle. Run s0 before s1 on the same GPU (s0 builds `_C`).

Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage, 4 run dir exists (use a new
`TAG`), 96 GPUs busy or missing. `fetch.py` inside w0: 5 hash/size mismatch, 6 download failed.

## What passes

`check.py` prints `STAGE <s> PASS|FAIL` with one line per gate. A gate passes when its JSON says
`pass` true. Coverage (number of checks or runs) is compared with the B200 reference
(`reference/b200-reference.json`, counts only); a different count is reported as a FINDING, not a
pass. H100 digests are never compared with B200 digests: H100 bits are their own qualification.

With weights, B200 reference: s0 517 passed, 0 skipped; s1 17 gates (row 03: 24 checks, 06/07: 17,
18-20: 36 / 24 / 18, row 14: 88, rows 27 / 28: 176 / 54 runs, row 39: 99, ...); s2 24 gated cells.
Without weights: s0 511 passed, 6 skipped; s1 15 gates.

Reported only, not part of the verdict: in s2 the released row-parallel cells (TP > 1) and the strict
vs golden cells differ as on B200, and the strict-grad-vs-autograd cell may print `SKIP cuda_oom` on an
80 GB card, as in the earlier H100 rounds.

## Collect and reply

```bash
python <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/collect.py <OUT>/<stage>-<TAG> <RESULTS>/<stage>-<TAG>
```

Run it per stage with the same `RLK`, `OUT` and `VS3_WEIGHTS` in the environment. It copies JSON, logs
and text files, masks paths, GPU UUIDs, PCI ids, private IPs and real-weight digests, and refuses any
file that still holds a host, user, job id or the weights path (exit 3: fix and rerun, do not copy by
hand). Push the results as one commit on branch `handoff/h100-vs3-new-rows-results-20261212`, on top of
this branch's commit, and send back: that commit SHA, which mode (weights / no weights), the three
`STAGE ... PASS|FAIL` lines, the driver version, and whether `<WEIGHTS>` was deleted.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
- Nothing from `<WEIGHTS>` goes into results, commits or messages.

## Rows 48-50 (stage a1)

The ablation rows are measurements, not gates. `check.py a1` passes when each report says `reproducible` and the two separate-process runs give the same digest. H100 digests are never compared with B200; the numbers in `row48/49/50_*.json` are the evidence. `collect.py` masks the row 48 digests when real weights were used.
