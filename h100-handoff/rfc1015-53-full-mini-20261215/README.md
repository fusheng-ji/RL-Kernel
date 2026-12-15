# H100 handoff: Vidu S3 full 24-layer Avatar-Mini gate (RFC #1015 row 53), 2026-12-15

## Why

RFC RL-Align/RL-Kernel#1015 row 53 (`full_mini_gate`): on the **whole** released Avatar-Mini BF16
backbone, a no-grad streaming rollout and the windowed training replay must agree exactly. Earlier
rows ran this on random weights and on a 2-layer slice of the released weights. This gate loads all
24 blocks plus the embed / timestep / final-layer tensors from the released checkpoint, runs a 9-chunk
rollout (KV cache with sink and window, eviction, a prompt change at chunk 4, a reference change at
chunk 7) and compares it with grad-enabled replays of the windows `(1,2)`, `(3,5)`, `(6,9)`. Every
per-chunk, per-step, per-stream velocity / latent / hidden digest, every recomputed prefix KV digest
and every noise draw must be equal (max abs diff 0). Two arms: `golden` (eager attention) and `strict`
(FA4 joint attention, Self-Replay); the strict arm also replays under two batch placements and checks
that the weight-gradient bytes repeat. 8 runs, 9516 compared entries.

**What it is not:** the weights are the released ones, but the conditioning inputs (caption states,
reference latents, speech features, noise) are seeded random tensors of the right shapes. It says
nothing about the text, audio and VAE front ends (rows 30-32), image quality, Editing-Mini or Pro.

**Code:** `<RLK>` = RL-Kernel at this README's commit (the gate commit on the merged #1043-#1055
stack). **Scripts:** use only
`h100-handoff/rfc1015-53-full-mini-20261215/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

**Environment:** the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with
`python` on `PATH`. Install nothing; `_C` is not needed (the gate imports none of it).

## Needs

* **1 idle H100, 80 GB** (compute capability 9.0; any other GPU exits 97). B200 peak memory was
  66.4 GiB: the weights (38 GB) are held once, only the three gradient-probe weights per block are cloned.
* **Weights, 38 GB, public, no token.** `GensPI/Vidu-S3` at revision `7c4b7ba85b3d`, files
  `avatar-mini/backbone/bf16/*` only (5 shards + config + index + export manifest). Stage `w0`
  downloads and verifies them (size + SHA-256, resumable) over HTTPS from huggingface.co; it needs about
  40 GB of free disk and no GPU. If the files are already on disk under a different root, point
  `WEIGHTS_DIR` at it: `fetch.py --verify-only` decides. `<WEIGHTS_DIR>` stays outside the checkout and
  outside `OUT`, and is **not** collected. Delete it afterwards if the disk is needed.

## Stages

| Stage | What | Hardware | Expected | Cap |
|---|---|---|---|---|
| **w0** | download + verify the 38 GB | any node with network and 40 GB disk | 10-30 min (B200 side: about 13 min) | 90 min |
| **f0** | verify weights, pytest `test_vs3_full_mini_gate.py` (2 CPU tests), the gate twice in separate processes | 1 H100 | about 10 min (B200: verify 2-3 min, gate 95 s + load 22 s each) | 45 min |

If a stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun with other
settings. An out-of-memory error on the 80 GB card is a finding: keep the log and change nothing.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/rfc1015-53-full-mini-20261215/scripts/stage.sh w0
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/rfc1015-53-full-mini-20261215/scripts/stage.sh f0
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default 0). `VS3_LOCAL_TMP=<node-local dir>` sets the
temp and Triton / Inductor cache location (default `/tmp`). The run prints `GATE ...` lines and
`STAGE w0|f0 PASS|FAIL` into `<OUT>/<stage>-<TAG>/verdict.txt`.

## Pass gate

`STAGE f0 PASS`: the weights verify; the 2 unit tests pass; each of the two repeats exits 0, runs on
compute capability 9.0, loads 24 of 24 blocks, passes all 8 runs (zero drift in every compared
entry, at least 9516 entries), has exactly the B200 reference's set of runs (arm, window, placement),
and the two repeats agree on the final-latent digest of every run. Whether the H100 final-latent digests
equal the B200 ones, the gate seconds and the peak memory are `NOTE` lines, never gated (the GEMM code
generation is per architecture). A failing run on H100 that passes on B200 is a finding: keep the logs
and change nothing.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/rfc1015-53-full-mini-20261215/scripts/collect.py <OUT>/f0-<TAG> <RESULTS>/f0-<TAG>
python3 <RLK>/h100-handoff/rfc1015-53-full-mini-20261215/scripts/collect.py <OUT>/w0-<TAG> <RESULTS>/w0-<TAG>
```

Commit `<RESULTS>` on a results branch `handoff/h100-rfc1015-53-results-20261215` (one commit, signed off,
no AI attribution lines). `collect.py` copies only `.json` / `.log` / `.txt`, replaces checkout, run, home
and environment paths, masks host lines, GPU UUIDs, PCI ids and private IPs, and refuses any file that
still holds a value of `<run>/.private`. The reports hold digests and counts only, no tensor. If it
prints `REFUSED`, fix nothing by hand: report which file.

## Not covered

Editing-Mini, Avatar-Pro and the refiner (rows 54 and later); a tolerance claim; TP / EP layouts;
the quantized (W4A8 / INT8) rollout, which the released CLI uses (rows 21-22, 47); real captions,
speech and VAE inputs (rows 30-32).

## B200 reference

`reference/b200-reference.json`: 8 of 8 runs pass with zero drift over 9516 entries, 24 of 24 layers,
2 of 2 tests; gate 62.8 s, load 22.3 s, peak 66.4 GiB. A smoke run with 2 layers (936 entries) passed
too. A dry run of both stages from a fresh clone of this commit on B200 (`VS3_DRY_RUN=1` only lifts the
compute-capability refusal there; `check.py` then fails its sm90 gate on purpose) is recorded in the reply
with this branch's SHA.
