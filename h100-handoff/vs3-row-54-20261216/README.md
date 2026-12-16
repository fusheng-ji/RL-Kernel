# H100 handoff: Vidu S3 full 29-layer Avatar-Pro gate (RFC #1015 row 54), 2026-12-16

## Why

RFC RL-Align/RL-Kernel#1015 row 54 (`full_pro_gate`, PR #1184): on the **whole** released Avatar-Pro
BF16 backbone (29 blocks, 256 experts, top-8, hidden size 4096), a no-grad streaming rollout and the
windowed training replay must agree exactly. The model does not fit on one card, so the gate spreads
the blocks over the cards of one node (contiguous split, 8 / 7 / 7 / 7 blocks on 4 cards); each block is
computed on one device with the single-GPU arithmetic. It runs a 9-chunk rollout (KV cache with sink and
window, eviction, a prompt change at chunk 4, a reference change at chunk 7) against grad-enabled replays
of the windows `(1,2)`, `(3,5)`, `(6,9)`. Every per-chunk, per-step, per-stream velocity / latent /
hidden digest, recomputed prefix KV digest and noise draw must be equal (max abs diff 0). Two arms:
`golden` (eager attention) and `strict` (FA4 joint attention, Self-Replay); the strict arm also replays
under two batch placements and checks that the weight-gradient bytes repeat. 8 runs, 11640 compared
entries. Autograd runs single-threaded (with several devices the multi-threaded backward sums shared
gradient contributions in arrival order), and the expert MLP keeps bf16 weights for backward.

**What it is not:** the weights are the released ones, but the conditioning inputs are seeded random
tensors of the right shapes. It says nothing about the text, audio or VAE front ends, image quality or
TP / EP at full size.

**Code:** `<RLK>` = RL-Kernel at this README's commit (row 54 head of PR #1184 plus this package).
**Scripts:** use only `h100-handoff/vs3-row-54-20261216/scripts/{stage.sh, fetch.py, check.py,
collect.py}`.

**Environment:** the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with
`python` on `PATH`. Install nothing; `_C` is not needed.

## Licence (read before downloading)

The Vidu S3 licence (GensPI/Vidu-S3 `LICENSE`, Sections I-II and V) grants download and use only in the
"Applicable Territory": every country except the **European Union, the United Kingdom, the United States
and the Republic of Korea**, unless the licensee holds separate written authorisation (Section II.3).
If the H100 site is in one of those territories, that authorisation is needed before `w54` runs. The
release owner confirmed on 2026-12-16 that the authorisation covers the site this package runs on.

## Needs

* **One node with 4 idle H100, 80 GB** (compute capability 9.0; any other GPU exits 97). The gate is one
  process: it cannot use cards on a second node.
* **Disk: at least 260 GB free.** `avatar-pro/backbone/bf16`, 59 files, 247.4 GiB (266 GB), pinned
  revision `7c4b7ba85b3d`, public, **no token**. `w54` downloads over HTTPS from huggingface.co and
  verifies size + SHA-256 (resumable). `<WEIGHTS_DIR>` stays outside the checkout and outside `OUT` and is
  **not** collected. **Delete it after collecting.**
* **Host memory** about 400 GB was used on the B200 side (the loader reads each block on the CPU first);
  give the job at least 200 GB.

## Stages

| Stage | What | Hardware | Expected | Cap |
|---|---|---|---|---|
| **w54** | download + verify 247.4 GiB | any node with network and 260 GB disk | about 1 h (depends on the link) | 3 h |
| **f54** | size-check weights, pytest (16 tests), the gate `REPEATS` times (default 2) | 1 node x 4 H100 | about 15 min (B200: load 101 s + gate 235 s per repeat) | 60 min |

If the window is short, `REPEATS=1` is enough for the gate; the second repeat only adds the
repeat-to-repeat comparison. If a stage hits its cap, stop it, keep the logs and report it as not
finished.

**Memory risk.** On B200 the peak allocated memory is 74.5 GiB on the 8-block card and 71.5 GiB on the
others. The same gate on B200 with every card's allocator capped at 78.0 GiB passed 8 / 8, so it is
expected to fit on 80 GB cards, with little margin. An `OutOfMemoryError` is a **finding**: `check.py`
prints a `FINDING` line, keep the logs and do not rerun with other settings.

**Two nodes are not supported.** A 2 x 4 H100 split would need a multi-process version of the streaming
driver (autograd across processes), which does not exist; it is not part of this package.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/vs3-row-54-20261216/scripts/stage.sh w54
RLK=<RLK> OUT=<OUT> TAG=r1 WEIGHTS_DIR=<WEIGHTS_DIR> bash <RLK>/h100-handoff/vs3-row-54-20261216/scripts/stage.sh f54
```

`GPUS=<ids>` lists the cards by `nvidia-smi` index (default `0,1,2,3`); `VS3_LOCAL_TMP=<node-local dir>`
sets the temp and Triton cache location (default `/tmp`). The run prints `GATE ...` lines and
`STAGE w54|f54 PASS|FAIL` into `<OUT>/<stage>-<TAG>/verdict.txt`.

## Pass gate

`STAGE f54 PASS`: the weights verify; the unit tests pass; each repeat exits 0, runs on compute
capability 9.0 over 4 cards, loads 29 of 29 blocks, passes all 8 runs (zero drift, at least 11640
entries), has exactly the B200 reference's runs (arm, window, placement), ran single-threaded autograd,
and the repeats agree on the final-latent digest of every run. Whether the H100 digests equal the B200
ones, the gate seconds and the peak memory are `NOTE` lines, never gated (GEMM code generation is per
architecture). A failing run on H100 that passes on B200 is a finding: keep the logs and change nothing.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/vs3-row-54-20261216/scripts/collect.py <OUT>/w54-<TAG> <RESULTS>/w54-<TAG>
python3 <RLK>/h100-handoff/vs3-row-54-20261216/scripts/collect.py <OUT>/f54-<TAG> <RESULTS>/f54-<TAG>
```

Commit `<RESULTS>` on a **local** results branch `handoff/h100-vs3-row54-results-20261216` (one commit,
signed off, no AI attribution lines) and report its SHA. **Do not push.** `collect.py` copies only
`.json` / `.log` / `.txt`, replaces checkout, run, home and environment paths, masks host lines, GPU
UUIDs, PCI ids and private IPs, and refuses any file that still holds a value of `<run>/.private`. In
any text you write, call the nodes node-a / node-b, write paths as `<PATH>`, and name no site. The
reports hold digests, counts and memory figures only, no tensor. If `collect.py` prints `REFUSED`, fix
nothing by hand: report which file.

## B200 reference

`reference/b200-reference.json`: 8 of 8 runs pass with zero drift over 11640 entries, 29 of 29 blocks on
4 cards (8 / 7 / 7 / 7), gate 235 s, load 101 s, peak 74.5 / 71.5 / 71.5 / 71.2 GiB. A dry run of both
stages from a fresh clone of this commit on B200 (`VS3_DRY_RUN=1` only lifts the compute-capability
refusal; `check.py` then fails its sm90 gate on purpose) is reported with this branch's SHA.
