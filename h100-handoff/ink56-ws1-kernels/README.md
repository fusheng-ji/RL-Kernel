# H100 handoff: INK-56 WS1 Triton kernels (embedding, short convs, O projection, softcapped logprob), 1 H100 (2026-12-04)

## Why

RFC #736 INK-56 needs a strict Inkling 2 Mini model whose training and inference forward passes give the
same bits. Five WS1 rows were scalar `_C` kernels or only built for one architecture on CUDA. They now have
Triton forward and atomic-free backward kernels:

- INK-06 token embedding: row gather + stable-sorted segment backward (the SM90 `_C` embedding is not built
  on other architectures);
- INK-10 short convolution and INK-16 dynamic K/V convolution: Miles `ShortConv` semantics on packed rows,
  `cu_seqlens` chunks with a carried state, state gradients, dynamic coefficients on the det-GEMM tile;
- INK-17 O projection + residual: the det-GEMM FP32 tile with the residual add in the epilogue;
- INK-32 / INK-40 selected logprob with the logit softcap fused into the kernels (no host `.tolist()`);
- INK-32 v2 (O3 of the INK-56 perf plan): the whole LM head (BF16 tensor-core GEMM + softcap + logprob) fused
  over INK-40's 64 global vocabulary tiles, so the FP32 `[T, 200058]` logits are never materialized;
  tile-recompute backward whose two GEMMs run on the moe-kernels dense TMA backend; plus int64 row offsets
  in `det_gemm`'s FP32 kernel;
- INK-22 visit cache: a non-native clone is recorded (or refused) instead of silent.

Every result so far comes from B200 (SM100). This round proves the same code on one H100 (SM90):

1. the Triton kernels compile and run on SM90;
2. on the same device, the forward equals its reference **bit for bit** (Miles `ShortConv` expression,
   `F.embedding`, `det_gemm + residual`, the unfused softcap + logprob path), and the INK-06 / INK-32 /
   INK-40 gradients equal theirs bit for bit;
3. every row is **batch invariant** (a row's bits do not depend on the other rows or their count), and the
   convolutions give the same bits for a full packed buffer, a chunked prefill with carried state, and a
   one-token decode;
4. the backward is **deterministic**: identical bits run to run and process to process;
5. the kernels capture in a CUDA graph and the replay equals eager;
6. how fast the kernels are on H100 at Inkling 2 Mini shapes.

Every check compares on the same device. Bits may differ from B200; that is not a failure (W2 records it for
information only).

Code: commit `8bb4cb533eb0301571b1b9ebb57819952af981de`, tree `a603775f8886e96379649ed66da6225105fce2e9`
(signed-off commits on `cab48e08a`: the WS1 kernels `23d87e89a`, this runbook, the fused LM head `33554215f`, a
merge of the moe-kernels branch at `d6038218e` for its dense TMA GEMM, `e6224d163`, which moves the LM head
backward GEMMs onto it, and a second merge of the moe-kernels branch at `796876ffd` so both runbooks use the
same dense GEMM tiles on SM90; its B200 bits are unchanged). The merge also brings the moe-kernels code, tests and runbook folder; this round does
not run them (the moe-kernels runbook covers them). The kernels are pure Triton: **no `setup.py` build is needed and
`rl_engine._C` is not required** (without it, the `_C` timing columns and a few `_C` reference tests are
skipped). This folder only holds the runbook and its scripts; it changes no code.

| Stage | What | Hardware | Time on B200 | Ask |
|---|---|---|---|---|
| **W0** | environment, SM90 check, kernels import | 1 H100 | 5 s | 5 min |
| **W1** | 35 new tests three times + existing tests of the touched modules | 1 H100 | 65 s (first run compiles) | 15 min |
| **W2** | output/gradient sha256 in two processes, same-device checks | 1 H100 | 56 s | 15 min |
| **W3** | timings at 1 / 64 / 4096 / 16384 tokens (logprob 1 / 64 / 1024 / 4096) | 1 H100 | 43 s | 30 min |

All four stages fit one single-GPU slot of **1 h**. They need nothing from the 2 x 4 queue. Peak GPU memory
is 15.3 GiB (W3, INK-32/40 logprob at 4096 x 201024 FP32 logits; every other row stays under 3.5 GiB at
16384 tokens), so an 80 GB card is enough. Disk: under 1 GB (Triton cache and outputs).

## Rules (as in the earlier rounds)

- Detached worktree at the code commit. `git status --porcelain --untracked-files=no` must be empty before
  and after; `run_ws1.sh` checks the commit, the tree and the status and stops (exit 2) otherwise.
  Change no file.
- **Install nothing.** No `pip install`, no `setup.py`. Use an existing environment (below).
- One GPU visible, nothing else running on it.
- Report failures as they are. Change no test, bound or script to make a result pass. A failed or partial
  stage is copied unchanged to `not-green-attempts/`; rerun only with a new `TAG` (the script refuses to
  reuse an output folder).
- Push only the results branch. No PR, no comment.
- Redact everything sent back (see "Return"). `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<PY>` = the python of an existing environment. B200 used **torch 2.13.0+cu130, Triton 3.7.1,
Python 3.12.14**. Use the same versions if such an environment exists on the H100 side; otherwise use what
is there and **report the versions as a deviation** in `SUMMARY.md` (W0 records them). Nothing else is
needed: no vLLM, SGLang, miles, weights or downloads.

Placeholders: `<REPO>` a clone of the fork, `<W>` a new detached worktree, `<WORK>` a scratch directory
(outputs, Triton cache, temp files), `<THIS_DIR>` this folder inside the handoff checkout, `<TAG>` a fresh
name per attempt (`r1`, `r2`, ...).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git <handoff branch>
git worktree add --detach <W> 8bb4cb533eb0301571b1b9ebb57819952af981de
git -C <W> log -1 --format='%H %s'
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
```

## Run

```bash
export CUDA_VISIBLE_DEVICES=<one H100>
W=<W> PY=<PY> WORK=<WORK> TAG=<TAG> bash <THIS_DIR>/scripts/run_ws1.sh W0 W1 W2 W3
```

Each stage writes `<WORK>/ink56-ws1-<TAG>/<stage>/` and one line `<stage> PASS|FAIL <seconds>` to
`<WORK>/ink56-ws1-<TAG>/verdicts.txt`. A FAIL does not stop the later stages. Stages can also be run one at
a time (same command with one stage name, same `TAG` only for stages not yet run).

## Expected and pass gates (same as B200)

- **W0** PASS: `env.txt` shows `capability 9.0`, `visible_gpus 1`, `kernels_import_ok`, and the code commit
  and tree above. `rl_engine_C_available` may be `False` (expected without a build). `gpu.txt` has the card
  name, memory, driver and compute capability only.
- **W1** PASS: all three runs of the new file end with `35 passed` and the existing tests exit 0
  (`runs.txt`). The 35 tests cover, per row:
  - INK-06: forward equal to `F.embedding`; gradient equal to the ordered FP32 fold, two runs identical;
    int32 / int64 ids; forward and backward captured in a CUDA graph;
  - INK-10 / INK-16: forward equal to Miles `ShortConv` bit for bit (static, and dynamic with det-GEMM
    coefficients); cuBLAS-coefficient Miles within `3e-2`; chunked prefill (chunk sizes 2, 1, 38, 29),
    decode and row-history decode equal the full buffer; packing order and padding rows do not change a
    row; backward incl. state and next-state gradients within `2e-4` of an FP64 autograd reference, two
    runs identical; full backward through the coefficient GEMM; decode step captured in a CUDA graph;
  - INK-17: equal to `det_gemm` FP32 + residual (with and without bias) bit for bit; close to the scalar
    reference; rows 1 / 7 / 64 / 129 out of 1000 equal the full call; backward deterministic, residual
    gradient exact; graph capture;
  - INK-22: native clone has no fallback; with the extension off the fallback is recorded, and
    `strict=True` raises;
  - INK-32 / INK-40: fused forward and gradients equal the unfused path bit for bit; rows invariant; graph
    capture with `validate=False`; INK-40 never builds a host `MaskSpec`;
  - INK-32 v2 tensor-core LM head: LSE and logprob within `1e-5` of an FP64 reference on the same MMA
    logits, within `1e-4` of the FFMA path; 1 / 5 / 129 rows (and a repeated batch) give the same logprob,
    LSE and `dH` bits as the full call; backward deterministic, close to FP32 autograd (relative `5e-3`),
    padded rows zero; forward and backward captured in a CUDA graph;
  - `det_gemm` FP32 kernel: a 10800 x 200058 output (past 2**31 elements) has the same last rows as a
    5-row call.
  A failure of any bitwise test on SM90 is a real finding: keep the log, do not rerun it away.
  B200: `35 passed` three times; existing tests `20 passed, 2 skipped` with an Inkling `_C` build,
  `18 passed, 4 skipped` without one.
- **W2** PASS: `compare.txt` reads `two_processes_identical True`, `same_device_checks 26 failed []` and
  `VERDICT PASS`. The `informational_same_bits_as_b200` lines count, per row, the hashes equal to
  `reference/b200-digest.json`; any value is acceptable, just report it. B200: all as above; four processes (two attempts, with and without an Inkling `_C`) gave identical
  digests.
- **W3** PASS = the benchmark finishes (rc 0). There is no speed gate; report `bench.md`. B200 reference
  (idle GPU): `reference/b200-bench.json`. What B200 showed (idle GPU; at 1 and 64 tokens forward+backward is host bound on that node, about
  0.5-1 ms for every implementation, so compare forward+backward at 4096 and 16384 tokens):
  - short conv at 16384 tokens: forward 0.116 ms (2304 channels) / 0.058 ms (1024) vs Miles eager 1.60 /
    0.75 ms and the scalar `_C` 0.27 / 0.13 ms; forward+backward 0.84 / 0.85 ms vs `_C` 5.39 / 4.40 ms and
    Miles 3.85 / 1.89 ms;
  - dynamic K/V conv at 16384 tokens: forward 0.128 ms vs Miles 1.02 ms; forward+backward 1.18 ms vs Miles
    2.29 ms (the scalar `_C` row covers K and V together on precomputed coefficients);
  - O projection (FP32 FFMA det-GEMM tile): 1.38 ms forward at 16384 tokens vs cuBLAS BF16 0.20 ms; on the
    scalar `_C`'s square contract 1.03 ms vs 321 ms;
  - softcapped logprob, fused vs unfused at 4096 tokens: INK-32 1.54 vs 3.84 ms forward, 2.89 vs 8.35 ms
    forward+backward; INK-40 2.36 vs 6.45 ms and 3.75 vs 13.4 ms;
  - LM head, hidden -> selected logprob at 4096 tokens: tensor-core v2 forward 8.57 ms vs 39.4 ms for the
    FFMA path and 18.8 ms for cuBLAS FP32 logits + eager softcap/`log_softmax`; forward+backward 23.8 vs
    149.4 / 50.4 ms (6.7 vs 39.7 / 13.5 ms at 1024 tokens). With the previous pointer-load backward GEMMs
    (`33554215f`) forward+backward was 69.3 ms. At 1 token the v2 forward takes 0.71 ms (64 programs) vs
    2.9 ms (FFMA) and 0.31 ms (cuBLAS). The v2 path needs about 1 GiB beyond the inputs for
    forward+backward (the weight gradient plus one chunk), against 13 GiB peak for the FFMA path at 4096
    tokens;
  - embedding forward equals `F.embedding` (0.049 vs 0.045 ms at 16384 tokens); forward+backward 0.70 vs
    0.86 ms.

If W0 fails because the card is not SM90, stop and report. If any stage hits a Triton compile error on SM90,
keep the whole log (it is the finding) and continue with the other stages.

## Return

Branch `handoff/h100-ink56-strict-results-20261204` on the fork (shared with the other INK-56 parts),
folders:

- `results/ink56-ws1-W0/` ... `results/ink56-ws1-W3/`: the green stage folders, copied from
  `<WORK>/ink56-ws1-<TAG>/<stage>/`, plus `results/ink56-ws1-verdicts.txt`;
- `results/ink56-ws1-SUMMARY.md`: one line per stage (PASS/FAIL, seconds), the versions from `env.txt`,
  the W2 `informational_same_bits_as_b200` lines, the W3 table, and any deviation (environment versions,
  reruns and why);
- `not-green-attempts/ink56-ws1-<stage>-<TAG>/`: every failed or partial attempt, unchanged except for
  redaction.

Contents to return per stage: W0 `env.txt`, `gpu.txt`; W1 `runs.txt`, `pytest-new-{1,2,3}.txt`,
`pytest-existing.txt`; W2 `digest-a.json`, `digest-b.json`, both `.log`, `compare.txt`; W3 `bench.json`,
`bench.md`, `bench.log`. **Do not return** the Triton cache or the temp folder (`<WORK>/triton-cache-*`,
`<WORK>/tmp-*`).

Redaction before the commit: copy the stage folders into the results checkout, then run the helper on the
copy (never on the originals):

```bash
W=<W> PY=<PY> WORK=<WORK> bash <THIS_DIR>/scripts/redact.sh <results checkout>/results
```

It replaces `<W>`, `<WORK>`, the environment prefix, `$HOME`, the host name (`node-a`) and the user name,
then scans for absolute `/home` `/data` paths, IP addresses, email, GPU UUIDs, PCI bus ids, UID/GID
patterns and scheduler words, and exits 1 with the hits if anything is left; fix those by hand and run it
again until it prints `REDACTION OK`. Also remove cluster, job, partition and account names it cannot know.
All returned files are text (`.txt`, `.log`, `.json`, `.md`); there are no binaries. Check that every
`.json` still loads after redaction:

```bash
for f in $(find <results checkout>/results -name '*.json'); do <PY> -c "import json,sys; json.load(open(sys.argv[1]))" $f || echo BAD $f; done
```

## What was run on B200

- `run_ws1.sh` end to end on an idle B200 from clean detached worktrees at the code commit, with
  `EXPECTED_CAP=10.0` (the only change from the H100 command): once with an Inkling `_C` build in the worktree (W0-W3 PASS) and once
  without (W0-W2 PASS; the environment's own `_C` lacks the Inkling symbols, so 4 existing tests skip).
  All four W2 processes produced the same digest (`reference/b200-digest.json`).
- `reference/b200-bench.json` / `b200-bench.md` and `reference/b200-digest.json` are that run's W3 and W2
  output.
- Peak memory measured separately: 15.3 GiB (logprob, 4096 tokens), 13.1 GiB (LM head rows, 4096 tokens),
  3.5 GiB (other rows, 16384 tokens).
- W2 on this commit: every row has the same hashes as on `33554215f` and `e6224d163`. Moving the LM head backward GEMMs to
  the moe-kernels backend keeps `dH` bit-identical at every size checked (256 to 4096 tokens) and keeps `dW`
  identical up to 1024 tokens (one row chunk); from 2048 tokens `grouped_wgrad` sums row chunks, so `dW`
  bits differ from `33554215f` there (the W2 row uses 256 tokens).

Not run anywhere: SM90. Everything in this folder is new to H100.
