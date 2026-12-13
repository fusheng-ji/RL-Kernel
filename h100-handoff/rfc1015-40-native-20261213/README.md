# H100 handoff: Vidu S3 native engine baseline (RFC #1015 row 40), 2026-12-13

## Why

RFC RL-Align/RL-Kernel#1015 row 40 (`native_engine_baseline`): reproduce the **released offline CLI**
of `shengshu-ai/Vidu-S3` on four GPUs for Avatar and Editing (Mini; Pro optional) and record, around it,
what row 55 (native vs native + RL-Kernel) later compares against: **native trajectories** (a digest
ledger of every backbone chunk, refiner window and decoded window), **latency per chunk**, and
**versioned logs**. Nothing here uses RL-Kernel kernels: this is the released engine as published,
run on Hopper, which is the platform the released SageAttention path (`sm90`) was written for.
B200 takes the FlashAttention path instead, so the H100 numbers are the ones that matter.

**Code:** `<RLK>` = RL-Kernel at this README's commit. The recorder is
`benchmarks/vidu_s3/native_baseline.py`; it imports the released code at run time and wraps three
names (`build_vidu_s3_model`, `generate_low_res`, `WVAEProcessor.streaming_decode_chunk`). Upstream
source is never copied or edited.

**Scripts:** use only `h100-handoff/rfc1015-40-native-20261213/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

## Prerequisites the operator can check up front

Run `stage.sh p0` (no GPU, about a minute) first: it checks every item below and exits with a
distinct code, so no time is burnt on a download that cannot work.

1. **Hugging Face token (gated text encoder).** Yes, one repository needs it:
   **`google/t5gemma-9b-9b-prefixlm-it`** (40.7 GB). The Hugging Face account behind the token must
   have **accepted the Gemma licence on that repository's page**. Everything else is public and
   needs no token (`GensPI/Vidu-S3`, `Wan-AI/Wan2.2-TI2V-5B`, `facebook/wav2vec2-base-960h`, the
   code on GitHub, PyPI, the PyTorch wheel host). The token comes **from the operator's own
   environment only**: `read -rs HF_TOKEN; export HF_TOKEN` in the shell that runs `stage.sh`. The
   scripts never write it to a file, never print it, send it only in an `Authorization` header to
   huggingface.co for that one repo, and `collect.py` refuses any result file that holds it (it reads
   `HF_TOKEN` from the environment, and also refuses anything shaped like `hf_...`). Do not paste it
   into a message or a command line. `p0` exit **11** = token not set, **12** = token set but
   huggingface.co answers 401 (bad token) or 403 (licence not accepted). A token is not needed when all
   files are already present and verified (see 2).
2. **Weights: download on the node, or pre-staged?** Neither is required: `<NATIVE_DIR>/model-root` can
   be **any directory the compute node can read** (a pre-staged copy on shared storage, copied or
   downloaded elsewhere), laid out as in `reference/files.json` (`dest` field). `w0` verifies every file
   by **size and SHA-256** against that pinned list, downloads only what is missing or mismatched, and
   needs neither network nor token when everything is present. To verify a pre-staged copy without
   downloading: `python3 $RLK/h100-handoff/rfc1015-40-native-20261213/scripts/fetch.py --verify-only
   <NATIVE_DIR>/model-root` (exit 0 = all 67 Mini files match; 5 = mismatch or missing). Earlier Vidu
   rounds deleted their weights afterwards and those were different files (BF16 shards), so assume
   nothing is staged. **Mini alone is enough** for the gate (n0, n1, n2); the Avatar-Pro set (+89 GB,
   `WITH_PRO=avatar`) only serves the optional n3.
3. **Outbound network from the H100 compute nodes** is not known to me. `p0` checks, with an HTTP HEAD
   each (proxy variables honoured), `huggingface.co`, `github.com` (code and the two attention wheels),
   `pypi.org` and `download-r2.pytorch.org`; exit **10** names the host that is unreachable. Needed by
   `w0` (huggingface.co) and `e0` (github, pypi, pytorch wheel host) only; **n0-n3 run offline**
   (`HF_HUB_OFFLINE=1`). `w0` and `e0` need no GPU, so run them on any host with network and a shared
   view of `<NATIVE_DIR>`; only n0-n3 need the 4-GPU node. If a host is blocked, stop and report which.
4. **Disk and driver.** `p0` exit **13** = not enough free space for what is still missing (+15 GB for the
   env); **14** = NVIDIA driver older than 580 (the CUDA 13 runtime; checked only where `nvidia-smi`
   exists, so run `p0` once on the GPU node too); **15** = no `git`, or neither `uv` nor `pip`.

| Need | Detail |
|---|---|
| GPUs | **4 H100 on one node** for n0-n3 (the released CLI hard-requires exactly 4 ranks, 4-way context parallel). |
| Disk | `<NATIVE_DIR>`: 114 GB Mini (+ 89 GB Avatar-Pro), outside the checkout and outside `OUT` (`stage.sh` refuses otherwise). |
| Python | `uv` provides CPython 3.14 (installed with `pip install --user uv` if absent); the system `python3` only runs `fetch.py`, `preflight.py`, `check.py`, `collect.py`. |

The weights, the upstream code and the env are licensed or third-party: never commit, copy into
results, or share them. Delete `<NATIVE_DIR>/model-root` after the last stage is collected if it was
downloaded for this run, and say so in the reply (a pre-staged copy is left alone).

## Staged plan

**Stage A (proves the environment, about 3 min of GPU on B200):** `p0`, `w0`, `e0`, then **`n0`**
(Mini-only, Avatar 4 s, run twice, plus the CLI's own `--check-only`). **Stop if n0 does not PASS** and
send back its verdict and logs. **Stage B, only after n0 PASS:** `n1` (Avatar-Mini 30 s), `n2`
(Editing-Mini full video), then optionally `n3` (Avatar-Pro 4 s).

## Stages

| Stage | What | Hardware | B200 reference | Cap |
|---|---|---|---|---|
| **p0** | pre-flight: network, token, disk, driver, tools | any node (GPU node for the driver) | 1 min | 10 min |
| **w0** | download + verify the Mini set (114 GB, 67 files) into `<NATIVE_DIR>/model-root`; `WITH_PRO=avatar` adds the Avatar-Pro W4A8 set (+89 GB) | any node with network | verify only (files already present) | 3 h |
| **e0** | clone `shengshu-ai/Vidu-S3` at `8bbc0e7fa769`, build the CPython 3.14 / torch 2.11.0+cu130 env, check the pins | any node with network | 44 s with a warm uv cache (expect ~10 min cold) | 45 min |
| **n0** | released CLI `--check-only` (Avatar, Editing) + Avatar-Mini smoke, 4 s (9 backbone chunks), run twice | 4 H100, one node | 192 s | 30 min |
| **n1** | Avatar-Mini official example, 30 s (61 backbone chunks, 60 refiner and 60 decode windows), run twice | 4 H100 | 1251 s | 75 min |
| **n2** | Editing-Mini official example, full 30 s source video (181 chunks), run twice | 4 H100 | 936 s | 60 min |
| **n3** | OPTIONAL Avatar-Pro (W4A8), 4 s, run twice; only with `WITH_PRO=avatar` at w0 | 4 H100 | 181 s | 45 min |

GPU time on the 4-GPU node for n0-n2 is about 45 min on B200 (a second repeat reuses the node's Triton
cache, so it is faster than the first); book **2 h** for n0-n3 on H100. w0 and e0 need no GPU: run them
first, anywhere.

If a stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun with other
settings. Run n0 first: it proves the recorder end to end in minutes. Triton caches are per run (node-local, deleted at the end).

## Run

```bash
export RLK=<RLK> OUT=<OUT> NATIVE_DIR=<NATIVE_DIR> TAG=r1
S=$RLK/h100-handoff/rfc1015-40-native-20261213/scripts/stage.sh
read -rs HF_TOKEN; export HF_TOKEN   # your own shell only; never in a file, a log or a message
export WITH_PRO=avatar               # optional: also p0/w0 for the Avatar-Pro set (n3); leave unset for Mini only
# stage A
bash $S p0
bash $S w0
bash $S e0
bash $S n0                           # stop here unless STAGE n0 PASS
# stage B
bash $S n1
bash $S n2
bash $S n3                           # optional, only if w0 fetched the Pro set
```

`VS3_LOCAL_TMP=<node-local dir>` sets where n0-n3 put temp files and Triton / Inductor caches
(default `/tmp`). `GPUS=<ids>` picks GPUs by `nvidia-smi` index (default `0,1,2,3`); only those must
be idle. Exit codes: 0 stage ran (verdict in `<run>/verdict.txt`), 2 usage, 4 run dir exists (use a new
`TAG`), 5 pin mismatch, 96 GPUs busy or missing. `fetch.py` inside w0: 5 hash/size mismatch,
6 download failed, 7 gated repo (no token / no access).

## What passes

`check.py` prints `GATE ... PASS|FAIL` lines and `STAGE <s> PASS|FAIL`. Gated facts: the process
exits 0, the upstream report says `passed`, every recorded output is finite, the call counts
(backbone chunks, refiner windows, decode windows) equal the B200 reference, and the released attention
path for the GPU is one the code supports. **Reported, not gated:** per-chunk latency (p50 / p90 / max,
chunks 2+ as the steady rate, chunks 0-1 carry prefill and JIT warm-up), whether the backbone keeps
up with 0.5 s per chunk, and whether the second repeat is bitwise equal to the first (a `False` is a
finding about the native engine, not a failure). H100 digests are never compared with B200 digests.

**B200 reference** (4 B200, `reference/b200-reference.json`; the second, warm repeat; context only except the counts):

| Scenario | backbone / refiner / decode calls | backbone p50 chunk (cold / warm) | refiner p50 | peak GPU memory | repeat bitwise equal |
|---|---|---|---|---|---|
| Avatar-Mini 4 s (smoke) | 9 / 8 / 8 | 531 / 267 ms | 350 ms | 17.9 GiB | yes |
| Avatar-Mini 30 s (n1) | 61 / 60 / 60 | 268 / 266 ms | 350 ms | 17.9 GiB | yes |
| Editing-Mini full (n2) | 181 / 181 / 181 | 79 / 80 ms | 128 ms | 13.0 GiB | yes |
| Avatar-Pro 4 s (n3) | 9 / 8 / 8 | 756 / 455 ms | 350 ms | 21.3 GiB | yes |

B200 takes the FlashAttention path (`flash_attn_func`); H100 takes `sageattn_qk_int8_pv_fp8_cuda_sm90`.
The first chunks of a cold node carry Triton / cuBLAS warm-up (chunk 0 6.4 s, chunk 1 2.7 s on B200); that
is why chunks 0-1 are excluded from the steady rate. Expect different H100 numbers: they are the point.

## Collect and reply

```bash
python3 $RLK/h100-handoff/rfc1015-40-native-20261213/scripts/collect.py $OUT/<stage>-r1 <RESULTS>/<stage>-r1
```

Run it per stage with the same `RLK`, `OUT` and `NATIVE_DIR` in the environment. It copies JSON, logs and
text files, masks paths, host lines, GPU UUIDs, PCI ids and private IPs, **skips every `private/`
directory** (output digests, the generated MP4, the upstream per-run report), and refuses any file that
still holds a host, user, job id, token, or the native dir, or any JSON key `digest` / `file_sha256`
(exit 3: fix and rerun, do not copy by hand). Push the results as one commit on branch
`handoff/h100-rfc1015-40-results-20261213`, on top of this branch's commit, and send back: that commit
SHA, the `STAGE ... PASS|FAIL` lines, the driver version, the GPU model, and whether
`<NATIVE_DIR>/model-root` was deleted.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
- Nothing from `<NATIVE_DIR>` goes into results, commits or messages.
- No generated video leaves the node.
