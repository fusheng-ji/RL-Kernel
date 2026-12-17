# H100 handoff: Vidu S3 full 24-layer Editing-Mini gate (RFC #1015 row 53), 2026-12-17

## Why

RFC RL-Align/RL-Kernel#1015 row 53 (`full_mini_gate`) covers Avatar-Mini **and** Editing-Mini. The
Avatar half has run on H100; this is the Editing half. On the **whole** released Editing-Mini BF16
backbone, a no-grad streaming rollout and the windowed training replay must agree exactly. The gate
loads all 24 blocks plus the embed / timestep / final-layer tensors from the released checkpoint,
prefills one caption and two references, streams 10 frames with their aligned source frames (KV cache
with sink and window, eviction) and compares with grad-enabled replays of the windows `(0,1)`,
`(3,5)`, `(6,9)`. Every per-chunk, per-step, per-stream digest, every recomputed prefix KV digest and
every noise draw must be equal (max abs diff 0). Two arms: `golden` and `strict`; the strict arm also
replays under two batch placements and checks that the weight-gradient bytes repeat. 8 runs, 6056
compared entries.

**What it is not:** the weights are the released ones, but the conditioning inputs (caption states,
reference and source latents, noise) are seeded random tensors of the right shapes. It says nothing
about the text and VAE front ends (rows 30-32), image quality, Avatar or Pro.

**Code:** `<RLK>` = RL-Kernel at this README's commit. **Scripts:** use only
`h100-handoff/vs3-row-53-editing-20261217/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

**Environment:** the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with
`python` on `PATH`. Install nothing; `_C` is not needed (the gate imports none of it).

## Needs

* **1 idle H100, 80 GB** (compute capability 9.0; any other GPU exits 97). B200 peak memory was
  48.2 GiB.
* **Weights, 24 GB, public, no token.** `GensPI/Vidu-S3` at revision `7c4b7ba85b3d`, files
  `editing-mini/backbone/bf16/*` only (4 shards + config + index + export manifest). Stage `w53e`
  downloads and verifies them (size + SHA-256, resumable) over HTTPS from huggingface.co; it needs about
  25 GB of free disk and no GPU. `<WEIGHTS_DIR>` stays outside the checkout and outside `OUT`, and is
  **not** collected. Delete it afterwards if the disk is needed.

## Stages

| Stage | What | Hardware | Expected | Cap |
|---|---|---|---|---|
| **w53e** | download + verify the 24 GB | any node with network and 25 GB disk | 5-20 min | 60 min |
| **e53** | verify weights, pytest `test_vs3_full_mini_gate.py` (5 CPU tests), the gate twice in separate processes | 1 H100 | about 8 min | 30 min |

If a stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun with other
settings. An out-of-memory error is a finding: keep the log and change nothing.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/vs3-row-53-editing-20261217/scripts/stage.sh w53e
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/vs3-row-53-editing-20261217/scripts/stage.sh e53
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default 0). `VS3_LOCAL_TMP=<node-local dir>` sets the
temp and Triton / Inductor cache location (default `/tmp`). The run prints `GATE ...` lines and
`STAGE w53e|e53 PASS|FAIL` into `<OUT>/<stage>-<TAG>/verdict.txt`.

## Pass gate

`STAGE e53 PASS`: the weights verify; the 5 unit tests pass; each of the two repeats exits 0, runs on
compute capability 9.0, is the `editing-mini` variant, loads 24 of 24 blocks, passes all 8 runs (zero
drift in every compared entry, at least 6056 entries) and has exactly the B200 reference's set of runs
(arm, window, placement), and the two repeats agree on the final-latent digest of every run. Whether
the H100 final-latent digests equal the B200 ones, the gate seconds and the peak memory are `NOTE`
lines, never gated (the GEMM code generation is per architecture). A failing run on H100 that passes on
B200 is a finding: keep the logs and change nothing.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/vs3-row-53-editing-20261217/scripts/collect.py <OUT>/e53-<TAG> <RESULTS>/e53-<TAG>
python3 <RLK>/h100-handoff/vs3-row-53-editing-20261217/scripts/collect.py <OUT>/w53e-<TAG> <RESULTS>/w53e-<TAG>
```

Commit `<RESULTS>` on a results branch `handoff/h100-vs3-row-53-editing-results-20261217` (one commit,
signed off, no AI attribution lines). `collect.py` copies only `.json` / `.log` / `.txt`, replaces the
checkout, run, weights, home and environment paths, masks host lines, GPU UUIDs, PCI ids and private
IPs, and refuses any file that still holds a value of `<run>/.private`. The reports hold digests and
counts only, no tensor. If it prints `REFUSED`, fix nothing by hand: report which file.

## B200 reference

`reference/b200-reference.json`: 8 of 8 runs pass with zero drift over 6056 entries, 24 of 24 layers,
5 of 5 tests; gate 62.0 s, load 10.3 s, peak 48.2 GiB.
