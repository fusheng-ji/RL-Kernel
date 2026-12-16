# H100 handoff: Vidu S3 row 43 (RFC #1015), 2026-12-16

## Why

RFC RL-Align/RL-Kernel#1015 (Vidu S3), row 43 `reward_input_boundary`. Reward models (lip-sync, identity, edit
fidelity, aesthetics) stay outside RL-Kernel; what RL-Kernel owns is the **input** a reward call receives. The row 43
module pins that input (decode path, pixel and PCM rules, per-chunk hashes of latents, frames and PCM, the reward as an
external id only) and its gate decodes fixed-seed synthetic latents with the **released** streaming LightVAE video
decoder and the DAC audio decoder. It has B200 results only; H100 shows that the same decode path is bitwise
reproducible on Hopper (two fresh decoder instances, two processes) and that the released pixel and PCM conversions equal
the reference rules there.

**Code:** `<RLK>` is a checkout of this branch. The branch carries the row 43 commit
`3e5505f040fc407c70fa94bb9620ede16a2190da` (stacked on PR #1165, row 42) as an ancestor; the stage exports exactly that
commit (`git archive`) into a node-local directory and runs the gate from it with the native engine's Python, so the
checkout is never edited. No RL-Kernel build is needed. (The row 43 PR branch is not on the fork yet: the commit
reaches you through this branch.)

## Prerequisites

- **Hardware: one idle H100** (driver 580 or newer). No second card, no NVLink.
- `<NATIVE_DIR>/{model-root, upstream, env}`:
  - `model-root` needs only three public files (3.6 GB): the Wan2.2 VAE, the LightVAE decoder and the audio VAE. Stage
    `w43` downloads and verifies them from the pinned revisions (no token, no gated repo). A row 40 model root works too.
  - `upstream` is the released code at `8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85` and `env` the CPython 3.14 / torch 2.11
    environment; stage `e43` builds both (the same as stage `e0` of the row 40 package). If a row 40 round left
    `<NATIVE_DIR>` in place, skip `e43`. `e43` needs github.com, pypi.org and the PyTorch wheel host, no GPU.
- **No backbone or refiner weights, no text encoder, no `HF_TOKEN`.** The stages run with `HF_HUB_OFFLINE=1`.

The VAE files, the upstream code and the env are licensed or third-party: never commit, copy into results, or share
them. Delete `<NATIVE_DIR>/model-root` after the stage is collected if it was downloaded for this run (a pre-staged copy
is left alone) and say so in the reply.

## Stages

| Stage | GPU | What | B200 | Cap |
|---|---|---|---|---|
| `w43` | 0 | fetch and verify the three VAE files | seconds when present | 15 min |
| `e43` | 0 | clone the released code at the pin, build the env (skip if present) | n/a | 40 min |
| `g43` | 1 | row 43 gate: process 1, then process 2 compared with the manifest of process 1 | about 1 min for both processes | 30 min |

`g43` is one job: **one H100 card**. If it hits the cap, stop it, keep the logs and report it as not finished. Do not
rerun with other settings.

What the gate does: three fixed-seed synthetic chunks (video latents `[48, 3, 32, 32]` per chunk -> frame counts
`[9, 12, 12]` at 512 x 512; audio latents `[64, 30]`) are decoded with fresh decoder instances `a` and `b` in one process.
It checks, per chunk, that frames, float output and PCM bytes are bitwise equal between `a` and `b`; that the released
pixel rule (`diff_to_uint8_pixels`) and PCM rule (`_waveform_bytes`) equal the reference rules in
`rl_engine/validation/models/vidu_s3_reward_boundary.py` bit for bit; that decoder outputs are finite, detached and the
right shape; that the manifests of `a` and `b` are identical; and, in process 2, that its manifest equals the one process 1
wrote. Reported, never gated: whether decoding all latent frames in one call equals the chunked decode. The latents are
synthetic: this tests the decode path, not the quality of a trajectory.

## Run

```bash
export RLK=<RLK> OUT=<OUT> NATIVE_DIR=<NATIVE_DIR> TAG=r1
S=$RLK/h100-handoff/vs3-row-43-20261216/scripts/stage.sh
bash $S w43
bash $S e43         # only if <NATIVE_DIR>/env and /upstream are not in place yet
bash $S g43
```

`VS3_LOCAL_TMP=<node-local dir>` sets where the exported source, temp files and Triton / Inductor caches go (default
`/tmp`). `GPUS=<id>` picks the GPU by `nvidia-smi` index (default `0`); only that one must be idle. Exit codes: 0 stage
ran (verdict in `<run>/verdict.txt` for `g43`), 2 usage or environment missing, 4 run dir exists (use a new `TAG`),
5 upstream not at the pin or VAE files missing or wrong, 7 commit not available, 96 GPU busy or missing.

## What passes

`check.py` prints one line per check and `STAGE g43 PASS|FAIL`. Gated: both gate processes exit 0; every gated check of
both reports passes; the check names equal the B200 reference; the **spec digest** equals the B200 one (it is built from
the public file hashes of the VAE files and the decode constants, so it shows the same pinned files and the same spec);
the frame counts equal the B200 ones. Reported: the device and timing, and whether the whole-vs-chunked decode is equal
(B200: True). A different check list or count than B200 is a FINDING, not a pass. **Frame, PCM and manifest hashes
are never compared with B200 and never printed**: they derive from the weights, so the reports and manifests stay under
`<run>/private/` and `collect.py` never copies them.

## Collect and send back

```bash
python3 $RLK/h100-handoff/vs3-row-43-20261216/scripts/collect.py $OUT/g43-$TAG <results>/g43
```

It copies the JSON, logs and text files of the run (not `.private`, not anything under `private/`), replaces checkout,
run, native-dir, Python-env and home paths with placeholders, masks host lines, GPU UUIDs, PCI ids and private IPs, and
**refuses** (exit 3) any file that still holds a host, user, job id, node name, home path or token, or a JSON key named
`digest` / `file_sha256`. If the VAE or upstream directories are symlinks into another tree, export
`COLLECT_EXTRA=<realpath of that tree>` so those paths are masked as well. The results go to **one local commit** in this
checkout (branch `handoff/h100-vs3-row-43-results-20261216`, files only under `results/`, no AI trailers, signed off);
**do not push it**. Wenbo names the SHA to push.

Send back: the branch, the SHA, `verdict.txt`, and the `rc.txt` of `g43`. Do not paste anything from `private/`.
