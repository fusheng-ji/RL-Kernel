# H100 handoff: Vidu S3 rows 55 and 46 (RFC #1015), 2026-12-16

## Why

RFC RL-Align/RL-Kernel#1015 (Vidu S3). Row 55 (`e2e_native_vs_rlkernel`, PR #1181) puts the RL-Kernel golden attention
inside the **released engine** and compares it with the engine as published; row 46 (`abl_attention_backend`, PR #1182,
which carries #1181) ablates the attention backend on the same trajectory. Both have B200 results only. On Hopper the
released engine's own kernel is **SageAttention** (INT8 QK, FP8 PV, `sm90`), not FlashAttention as on B200, so the H100
numbers are the ones that show what the quantised kernel does to the trajectory and the attention-level distance.

**Code:** `<RLK>` is a checkout of this branch (it also holds the row 40 package, whose stages `p0`, `w0`, `e0` build
the environment). The stage exports the **public head of PR #1182** (`git archive` of a pinned commit, fetched from the
public fork if absent) into a node-local directory and runs the gates from it with the native engine's Python, so the
checkout is never edited. No RL-Kernel build is needed: the golden attention is plain PyTorch.

| Stage | PR | Pinned head |
|---|---|---|
| `g55s`, `g55`, `g46` | #1182 `feat/vidu-s3-row46-attention-ablation` (on #1181, #1180 and the row 23 commit) | `fad155935ca779db8253e85da3bfcc0f31d571dc` |

## Prerequisites

The stages need exactly what the row 40 package builds: `<NATIVE_DIR>/{model-root, upstream, env}` (released code at
`8bbc0e7fa769`, the CPython 3.14 / torch 2.11 env, the Avatar-Mini weights, **114 GB**). If a previous round left it in
place, the stages only check it (exit 2 / 5 name what is missing). Otherwise build it first with the row 40 package,
unchanged, from `<RLK>/h100-handoff/rfc1015-40-native-20261213/` (its README holds the details):

- `p0` (pre-flight), `w0` (download and verify the weights, **needs the operator's own `HF_TOKEN`** for the gated
  `google/t5gemma-9b-9b-prefixlm-it`, the Gemma licence accepted), `e0` (clone and build the env; needs github.com, pypi.org
  and the PyTorch wheel host). `w0` and `e0` need no GPU. **The stages of this package need no token and no network**
  (`HF_HUB_OFFLINE=1`), except the git fetch of the pinned commit if it is missing (exit 7 if that fails). The token never
  goes into a file, a log or a message.
- **Hardware: 4 H100 on one node**, all idle (the released CLI hard-requires exactly 4 ranks, 4-way context parallel);
  driver 580 or newer.

The weights, the upstream code and the env are licensed or third-party: never commit, copy into results, or share them.
Delete `<NATIVE_DIR>/model-root` after the last stage is collected if it was downloaded for this run, and say so in the
reply (a pre-staged copy is left alone).

## Stages

| Stage | What | B200 (4 GPUs) | Cap |
|---|---|---|---|
| `g55s` | row 55 gate, Avatar-Mini 4 s (9 backbone chunks): native x2, RL-Kernel attention x2, RL-Kernel + shadow x1 | 322 s | 45 min |
| `g46` | row 46 ablation gate, Avatar-Mini 4 s: native, golden, `sage_ref` x2, `sage_ref` + shadow | 353 s | 45 min |
| `g55` | row 55 gate, Avatar-Mini 30 s (61 backbone chunks, 60 refiner / decode windows): the same five runs | 916 s | 90 min |

Run `g55s` first and **stop if it does not PASS** (send back its verdict and `gate.log`); then `g46`, then `g55`. Book the
4-GPU node for **3 h** (B200 total is about 26 min; the H100 native kernel is Sage, the first runs of a cold node carry
Triton / cuBLAS warm-up, and the RL-Kernel arm is about 3x slower per backbone chunk because the golden attention is eager
fp32). If a stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun with other settings.

What the gates do (details in the PRs): `row55_e2e_gate.py` runs the row 40 recorder around the released offline CLI with the
engine's attention call sites replaced at run time by the RL-Kernel golden attention (any call it does not recognise
raises; no fallback to the native kernel) and compares trajectory consistency, per-chunk latency and throughput.
`row46_attention_ablation_gate.py` runs native, golden BF16, and `sage_ref` (the row 23 statement of SageAttention's
quantisers with fp64 attention) and reports the drift of backbone latents, refiner latents and decoded frames against the
golden run, plus the attention-level distance to the native kernel. The attention-level bound is set to 0.25 relative L2 in
`stage.sh` (the B200 default for row 55 is 0.05): the native kernel on Hopper is Sage, so its distance to the BF16 golden
is expected to be larger; the value is reported either way.

## Run

```bash
export RLK=<RLK> OUT=<OUT> NATIVE_DIR=<NATIVE_DIR> TAG=r1
S=$RLK/h100-handoff/vs3-rows-55-46-20261216/scripts/stage.sh
bash $S g55s        # stop here unless STAGE g55s PASS
bash $S g46
bash $S g55
```

`VS3_LOCAL_TMP=<node-local dir>` sets where the exported source, temp files and Triton / Inductor caches go (default
`/tmp`). `GPUS=<ids>` picks 4 GPUs by `nvidia-smi` index (default `0,1,2,3`); only those must be idle. Exit codes: 0 stage ran
(verdict in `<run>/verdict.txt`), 2 usage or environment missing, 4 run dir exists (use a new `TAG`), 5 upstream not at the
pin, 7 PR commit not available, 96 GPUs busy or missing.

## What passes

`check.py` prints one line per check and `STAGE <s> PASS|FAIL`. Gated: the gate process exits 0 and writes its report;
every check of the report passes (rows 55: RL-Kernel repeats bitwise, attention ran on every rank, the native arm is native,
same engine-call sequence, all finite, attention distance within the bound; row 46: `sage_ref` repeats bitwise, same
engine-call sequence, all finite, distance within the bound, drift series complete and finite); call counts per role equal the
B200 reference. **Reported, not gated:** whether the **native** engine repeats bitwise (`native_repeats_bitwise`; with
SageAttention a `False` is a finding about the released engine, not a failure), the native attention path, the
attention-level distance, the trajectory drift tables, per-chunk latency and throughput, the first differing ledger entry.
A different count or check list than B200 is printed as a FINDING. **H100 digests and drift magnitudes are never compared
with B200**: the B200 values are printed next to them for context only.

**B200 reference** (`reference/b200-reference.json`, torch 2.11.0+cu130; native attention `flash_attn_func`):

| Stage | backbone / refiner / decode calls | worst attention distance (rel L2) | latency, RL-Kernel vs native (backbone p50) |
|---|---|---|---|
| `g55s` | 9 / 8 / 8 | 2.1e-3 | x1.28 |
| `g55` | 61 / 60 / 60 | 2.0e-3 | x3.19 (native 0.268 s, RL-Kernel 0.855 s) |
| `g46` | 9 / 8 / 8 | 0.077 (`sage_ref` vs native) | native 0.55 s, golden 0.70 s, `sage_ref` 1.22 s |

## Not covered on H100

- Avatar-Pro, Editing and any task other than Avatar-Mini; one prompt and one seed (a size of effect, not a distribution).
- Attention only: GEMM, MoE, norms and RoPE stay native in the engine. No FA4 strict arm (the engine env has no CUTLASS DSL).
- Reward curves (reward models stay outside RL-Kernel, row 43). Sparge and SLA arms (not installed in the engine env).
- Nothing about a weights-derived digest leaves the node: output digests, the generated MP4 and latents stay in the runs'
  `private/` directories.

## Collect and reply

```bash
python3 $RLK/h100-handoff/vs3-rows-55-46-20261216/scripts/collect.py $OUT/<stage>-r1 <RESULTS>/<stage>-r1
```

Run it per stage with the same `RLK`, `OUT` and `NATIVE_DIR` in the environment. It copies JSON, logs and text files,
masks paths, hosts, GPU UUIDs, PCI ids and private IPs, **skips every `private/` directory**, and refuses any file that
still holds a host, user, job id, token, the native dir, or any JSON key `digest` / `file_sha256` (exit 3: fix and rerun,
do not copy by hand; if `NATIVE_DIR` holds symlinks to other trees, list their real paths in `COLLECT_EXTRA=<dir>:<dir>`).
Push the results as one commit on branch `handoff/h100-vs3-rows-55-46-results-20261216`, on top of this branch's commit,
and send back: that commit SHA, the `STAGE ... PASS|FAIL` lines, the driver version, the GPU model, the per-stage seconds
from `rc.txt`, and whether `<NATIVE_DIR>/model-root` was deleted.

## Rules

- Do not edit the checkout; `stage.sh` warns if tracked files changed during a run.
- Do not push to this branch.
- Nothing from `<NATIVE_DIR>` goes into results, commits or messages. No generated video leaves the node.
- `scripts/make_reference.py` rebuilds the reference from B200 runs of this package; it is not part of the H100 run.
