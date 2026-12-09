# H100 handoff: Vidu S3 row 14 with real weights (RFC #1015), 2026-12-09

## Why

Row 14 is the core gate of RFC RL-Align/RL-Kernel#1015: a no-grad streaming rollout and a
grad-enabled windowed replay must give the same velocities, latents, prefix KV and noise draws,
bit for bit. The first H100 round (handoff `vs3-rfc1015-20261208`) ran it on synthetic fixtures
only: 80/80 runs passed, but the real-weight arm (an Avatar Mini 2-layer slice of the released
checkpoint) was left out, because that handoff carried no weights. On B200 the real-weight arm
passes: 8 runs, 936 compared entries.

This handoff runs the same gate with `--weights`, so H100 covers the real-weight arm too.
The gate also reruns the 80 synthetic-fixture runs (about a minute).

Dry run on 1 B200 from a fresh checkout of this commit, with these scripts: w0 downloaded and verified
the three files; w1 PASS 20/20 (gate 54 s, 88/88 runs); `collect.py` left no real-weight digest; a
`<WEIGHTS>` inside `OUT` was refused (exit 2).

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit, the head of PR
RL-Align/RL-Kernel#1050 (rows 11-14). The gate is `benchmarks/vidu_s3/streaming_replay_gate.py`.

**Scripts:** use only `h100-handoff/vs3-row14-weights-20261209/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

**Environment:** the same H100 RL-Kernel env as round 1 (torch 2.13.0+cu130, Triton 3.7.1,
vLLM 0.30.0 for FA4), with `python` and `ninja` on `PATH`. Install nothing.

**Weights:** `fetch.py` downloads three files of the public, ungated Hugging Face repo
`GensPI/Vidu-S3` at revision `7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6`:
`avatar-mini/backbone/bf16/{config.json, model.safetensors.index.json, model-00001-of-00005.safetensors}`
(7.9 GB; layers 0-1 and the embeddings all sit in shard 1). Every file is checked against a pinned
SHA-256. Put them in a directory `<WEIGHTS>` on storage the compute node can read, **outside the
checkout and outside `OUT`** (`stage.sh` refuses otherwise). The weights are licensed by their
publisher: never commit, copy into results, or share them. Delete `<WEIGHTS>` after w1 is
collected and say so in the reply.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **w0** | download + verify the 3 files into `<WEIGHTS>` (needs HTTPS to huggingface.co) | any node with network, no GPU | 45 min |
| **w1** | verify the files again, build `_C` for sm_90, env check, row 14 gate with `--weights <WEIGHTS>` | 1 H100 | 30 min |

w0 can run on a login or transfer node if compute nodes have no network; w1 does not touch the
network (`HF_HUB_OFFLINE=1`). If w0 cannot reach huggingface.co (exit 6), stop and report it.
If a stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun
with other settings.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-row14-weights-20261209/scripts/stage.sh w0
RLK=<RLK> OUT=<OUT> TAG=r1 VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-row14-weights-20261209/scripts/stage.sh w1
```

`VS3_LOCAL_TMP=<node-local dir>` sets where w1 puts its per-run Triton and Inductor caches
(default `/tmp`). `GPUS=<id>` picks the GPU (default 0).

Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage, 4 run dir exists (use a new
`TAG`), 96 GPU busy. `fetch.py` inside w0: 5 hash/size mismatch, 6 download failed.

## What passes

`check.py` writes `verdict.txt`, one PASS/FAIL line per check and a final `VERDICT`.

- **w0:** fetch rc 0 and all three SHA-256 match.
- **w1:** verify, build and gate rc 0; `fa4 True`; `_C` built in this checkout; gate `pass` true;
  summary 88 runs, 88 passed, 12,480 compared entries; and each of the 10 (fixture, arm) cells has
  the same number of runs and compared entries as on B200, including the two real-weight cells
  `avatar-mini-real-L0-1/golden` (3 runs, 316 entries) and `/strict` (5 runs, 620 entries).

Every comparison inside the gate is H100 against H100 (rollout vs replay, same run, same GPU).
`reference/b200-reference.json` holds B200 counts for coverage only; never compare H100 digests
with B200 digests.

## Collect and reply

```bash
RLK=<RLK> OUT=<OUT> VS3_WEIGHTS=<WEIGHTS> python <RLK>/h100-handoff/vs3-row14-weights-20261209/scripts/collect.py <OUT>/w0-r1 <RESULTS>/results/w0-r1
RLK=<RLK> OUT=<OUT> VS3_WEIGHTS=<WEIGHTS> python <RLK>/h100-handoff/vs3-row14-weights-20261209/scripts/collect.py <OUT>/w1-r1 <RESULTS>/results/w1-r1
```

`collect.py` masks the checkout, run, output, weights, env and home paths, GPU UUIDs and PCI ids,
and refuses any file that still holds a host, user, job, node, home or weights-dir value.
Real-weight results leave with counts and pass/fail only: it drops `final_latent` from every
real-weight run in `row14.json` and masks any hex digest under a real-weight run, a real-weight
failure, or a log line naming the real-weight fixture. Exit 3 means it refused a file: fix nothing
by hand, report it.

Commit `<RESULTS>/results/` as one commit on a new branch from this handoff commit and push it.
Reply with: the results branch and SHA, both `VERDICT` lines, the `row14 rc=… seconds=…` line,
`env.txt`, and confirmation that `<WEIGHTS>` was deleted.

## Rules

- Clean tree before and after (`stage.sh` records both). GPU idle at start. Install nothing.
- No NCCL variables (single GPU).
- Triton and Inductor caches node-local and unique per run (`stage.sh` does this).
- No paths, hostnames, user names, job ids or node names in anything committed; `collect.py`
  checks this.
- No weights, no tensors and no digests from the real-weight arm in anything committed.
