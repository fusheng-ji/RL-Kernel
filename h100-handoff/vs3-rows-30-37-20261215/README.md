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
`transformers` as in that env), `python` and `ninja` on `PATH`. Install nothing. Row 37 reads no weights and
needs no network. Row 30 reads the weights in the next section. The only other network use is a git fetch if a
pinned commit is missing (exit 7 if that fails).

Dry run on B200 (2 GPUs, one job, from the scripts at the commit before this README line): `r30` with both real arms PASS
(20 tests, 279 digest keys identical across two processes, real y_proj Avatar Mini and Pro within tolerance, real encoder
tables equal to the B200 reference), `r30` without weights ends `INCOMPLETE` with exit 5 and `real_encoder rc=5` in
`rc.txt`, `r37` PASS at world 2 (TP 1 and 2 collective calls and payload bytes equal to B200). `collect.py` exit 0 on all
three with no path, host, job id, private IP, GPU UUID or real-weight digest left. The gated encoder download (`w30`
encoder part) could not be dry-run without a token and was not run; the Vidu part was verified against existing files.

## Weights for the row 30 real arms (full experiment)

Row 30 runs the **real T5Gemma 9B encoder arm** and the **real `y_proj`** next to the tiny arms. Both need weights
that the operator fetches on the H100 side; nothing is copied from the B200 side, and no token, weight or
digest is in this repo.

| What | Source | Size | Access |
|---|---|---|---|
| T5Gemma 9B encoder half (`VS3_T5_ENCODER`) | `google/t5gemma-9b-9b-prefixlm-it`, config / tokenizer files and the safetensors shards holding `model.encoder.*` | about 18 GB | **gated** (Gemma terms): `HF_TOKEN` of an account that accepted them |
| Vidu S3 `y_proj` shards (`VS3_WEIGHTS`) | public `GensPI/Vidu-S3`, pinned revision and SHA-256: Avatar Mini shard 1, Avatar Pro shard 1 and their config / index files | about 15 GB | public |

Both go on node-local (or any compute-readable) storage **outside the checkout and outside `OUT`** (`stage.sh`
refuses otherwise): about 33 GB free in total. Fetch (needs network to huggingface.co, no GPU):

```bash
RLK=<RLK> OUT=<OUT> TAG=w1 HF_TOKEN=<token of an account that accepted the Gemma terms> \
  VS3_T5_ENCODER=<ENCODER> VS3_WEIGHTS=<WEIGHTS> \
  bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh w30
```

`w30` writes `STAGE w30 PASS|FAIL`; exit codes of the fetchers: 5 file missing / size or hash mismatch, 6 download
failed (no network, no access to the gated repo). `w30` only writes the weights into the two directories; it
writes no token anywhere. The weights are licensed by their publishers: never commit, copy into results or share
them, and delete `<ENCODER>` and `<WEIGHTS>` after `r30` is collected and say so in the reply.

**If the weights are absent:** `r30` still runs the tiny arms, but prints `real-encoder arm not run (weights
absent)`, records `real_encoder rc=5` in `rc.txt`, ends with `STAGE r30 INCOMPLETE` and exits 5 (it never reports a
plain PASS). Set `VS3_TINY_ONLY=1` only to run the tiny arms on purpose (the verdict is still INCOMPLETE).

## Stages

| Stage | What | Hardware | Cap |
|---|---|---|---|
| `w30` | fetch the row 30 weights (above) | any node with network, no GPU | 60 min |
| `r30` | build; `test_vs3_t5gemma_caption.py`; the row 30 gate in two separate processes (tiny random-weight T5Gemma-config encoder: placement invariance of SDPA / SDPA-math / eager, determinism, 3584 -> 4096 projection against float64, caption-state cache with the row 13 caption KV cache; **and, with the weights, the real T5Gemma 9B encoder arm (default SDPA and math backend, fixture and 4096-token placements vs alone) and the real `y_proj` of Avatar Mini and Pro**); digest compare | 1 H100 | 60 min |
| `r37` | build; CPU pytest (8 tests); the audit in two separate processes, one rank per GPU, `--tp 1,2`: strict TP block vs `qkv_int8` / `moe_fused` arms, bytes, collective counts, drift | 2 H100 on one node (TP 1 and 2); 1 H100 gives TP 1 only | 30 min |

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_T5_ENCODER=<ENCODER> VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh r30
RLK=<RLK> OUT=<OUT> TAG=r1 GPUS=0,1 bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh r37
```

`GPUS=<ids>` picks GPUs by `nvidia-smi` index (default `0` for `r30`, `0,1` for `r37`); only those must
be idle. If only one GPU is free, run `r37` with `GPUS=0` (TP 1 only) and say so. `VS3_LOCAL_TMP=<node-local dir>`
sets where the exported source, temp files and Triton / Inductor caches go (default `/tmp`). `r30` and `r37`
can run at the same time on different GPUs. Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage,
4 run dir exists (use a new `TAG`), 7 PR commit not available, 96 GPUs busy or missing.

## What passes

`check.py` prints `STAGE <s> PASS|FAIL`. `r30`: build, pytest, both gate processes `pass`, the two processes give
identical digests (279 keys with the real arms, 171 without), the random and real projections are within tolerance and deterministic, both real encoder arms repeat bit-equal, all caption-cache checks true.
`r37`: build, pytest, both processes `gated_pass` and `reproducible`, the two processes give the same report
digest. Counts (pytest, digest keys, projection cases, cache checks, row 37 collective calls and payload
bytes per TP, layer and arm) are compared with `reference/b200-reference.json`; a different count is a
FINDING, not a pass. H100 digests are never compared with B200 digests, and the drift numbers (row 37) and
the encoder placement-invariance tables (row 30, tiny and real: placements equal to alone, max abs diff) are reported
next to the B200 values, not gated: they are measurements of the H100 kernels. Real-weight digests stay on the H100
side (`collect.py` masks them); only counts and the tables come back.

## Not covered on H100

- **Row 30 pipeline-parallel and tensor-parallel encoder splits** (the released 4-device layout): not exercised
  anywhere; the real encoder arm runs on one card, encoder half only.
- **Row 30 real arms need the weights above**; without them the verdict is INCOMPLETE, not PASS.
- **Row 37 TP 4 and TP 8** are not covered on H100 (2 GPUs: TP 1 and 2; with 1 GPU, TP 1 only). B200 covered TP 1, 2, 4.
  Row 37 is an audit arm and reports nothing bitwise.

## Collect and reply

```bash
python <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/collect.py <OUT>/r30-<TAG> <RESULTS>/r30-<TAG>
python <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/collect.py <OUT>/r37-<TAG> <RESULTS>/r37-<TAG>
```

Run it per stage with the same `RLK`, `OUT`, `VS3_T5_ENCODER` and `VS3_WEIGHTS` in the environment. It copies JSON, logs and text files, masks paths,
GPU UUIDs, PCI ids, private IPs and every real-weight digest, and refuses any file that still holds a host, user or job id (exit 3: fix and
rerun, do not copy by hand). Push the results as one commit on branch `handoff/h100-vs3-rows-30-37-results-20261215`,
on top of this branch's commit, and send back: that commit SHA, the two `STAGE ... PASS|FAIL` lines, the
GPUs used (and the TP sizes run), and the driver version.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
