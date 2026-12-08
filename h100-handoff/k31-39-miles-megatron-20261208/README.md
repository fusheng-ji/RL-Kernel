# H100 handoff: Kimi-K3.1 Miles Megatron trainer adapter (RFC #924 item 39), 1 H100 + optional 1 x 4 H100

## Why

RFC RL-Align/RL-Kernel#924 item 39 (`miles_megatron_adapter`, draft PR #1003) binds RL-Kernel's strict operators
into Miles' Megatron trainer for Kimi-K3.1. It changes no Miles or Megatron file. A `sitecustomize` bootstrap
rebinds Miles module globals, and only when `RL_KERNEL_KIMI_K31_STRICT=1`.

Bound seams under the default contract `ARITH=v3`:

| Group | Miles call site | RL-Kernel operator |
|---|---|---|
| `kda` | `linear_attn.kda_recurrence` | strict KDA chunk recurrence |
| `kda_conv` | `linear_attn.causal_short_conv` | `kda_short_conv` (#983) |
| `kda_norm` | `linear_attn.rms_norm_gated` | `rmsnorm_gated_cuda(activation="sigmoid", dweight_tile_rows=256)` (#468 kernel; dW by the fixed-shape tile tree) |
| `rmsnorm` | TE `RMSNorm.forward` | strict RMSNorm |
| `attn_res` | AttnRes block mixing | strict AttnRes |
| `situ_glu` | SiTU-GLU activation | `situ_glu` |
| `dsa_topk` | DSA indexer top-k | stable top-k |
| `logp` | `compute_log_probs` and score centering's `selected_log_probs_and_entropy` | strict selected-token logp |

The trainer records every call in a readback ledger.

On one B200 in the Miles Kimi-K3.1 image, all gates below pass. This handoff repeats them on **Hopper (SM90)**:
* G1: the gate run on 1 H100;
* G2 (optional): the score-centering logp at TP2 and TP4 on 4 H100 of one node.

None of the bound operators has an SM90-only path; `_C` is built for the visible GPU. **H100 bits are compared
with H100 bits only**, never with the B200 SHAs in `reference/`.

| Stage | What | Hardware | Time (B200) | Limit to ask |
|---|---|---|---|---|
| **I0** | import the Miles Kimi-K3.1 image (46 GB); skip if item 40's handoff already did | no GPU, enroot | about 50 min | 3 h |
| **M0** | clone Miles at `e48b551` | no GPU | 2 min | 15 min |
| **G1** | build `_C`, 58 unit tests, logprob-path probe, 17 fixture arms, gated-norm latency bench, gates | 1 H100 | 25 min | 1 h 30 |
| **G2** (optional) | strict score-centering logp, TP2 and TP4 vs TP1 and vs Miles | 1 x 4 H100 | 5 min | 30 min |

Order: I0 -> M0 -> G1 -> G2. G1 fits in any free H100; it can run beside other work on the same node.
G2 needs four idle H100 of one node and must run after G1 in the same `<W>`, because it reuses G1's `_C` build.
There is no multi-node part and no NCCL variable.

**No checkpoint is needed.** The fixture is the pinned Kimi-K3.1 release config, cut to 4 or 13 decoder layers
with original widths: 4 layers with 64 experts and 3072 + 1024 packed tokens, or 13 layers with 16 experts
and 768 + 256 packed tokens, filled with deterministic weights. Miles builds it through its own
`get_model` path, including `enforce_marked_param_dtypes`, so the KDA conv weights are FP32.

## Tree

`<W>` is the handoff branch's tip. Its parent, `7f503b458`, is the code under test: draft PR #1003's head
(`ARITH=v3`). This folder only adds the runbook and its scripts. `preflight.py` checks that the trees of these
paths equal the head's:
* `rl_engine/`
* `tests/`
* `csrc/`
* `scripts/`
* `setup.py`
* `benchmarks/benchmark_kimi_k31_kda_norm.py`

## Rules

* **Use a new, self-contained checkout.** Create `<W>` with `git init` + fetch, not `git worktree`: the container
  does not mount the parent repository. Before and after, `git status --porcelain --untracked-files=no` must be
  empty. Change no file.
  * The build writes `build/` and `rl_engine/_C*.so` into `<W>`. Both are untracked; that is expected.
* **Install nothing.** Everything runs inside the imported image. `preflight.py` stops the stage with exit 3 if
  any of these differs:
  * the code trees;
  * the Miles commit;
  * torch, CUDA, Triton, Transformer Engine, fla or Megatron-Core;
  * `ninja` or `pytest` is missing.
* **GPUs idle at start.** Every visible GPU must hold less than 1 GiB. Otherwise the stage exits 96. That is not
  a result: rerun with a new `TAG`.
* **Report failures as they are.** Change no script, bound or size. Keep a failed run's directory unchanged and
  rerun only with a new `TAG`. Out of memory is a result: report it.
  * `stage.sh` runs the 13-layer arms at 16 experts and 768 + 256 tokens (`EXPERTS13=16`,
    `SEQLENS13=768,256`): B200 peak 57.9 GiB allocated, 70.9 GiB reserved. At the gate script's B200 defaults
    (32 experts, 3072 + 1024 tokens) a 13-layer arm peaks at 155 GiB; at 16 experts and 4096 tokens, 143 GiB.
    The sizes change the bits, never the structure the gates check (visits per layer).
  * The two 13-layer native arms (`l13-native`, `sc-l13-native`: stock Miles with fla) are reported, not gated
    (see G1 pass).
  * The B200 dry run below held every GPU at 78.5 GiB free.
* **Push only** the results branch `handoff/h100-k31-39-miles-megatron-results-20261208`. No PR, no comment.
* **Redaction as before.** Nothing pushed may contain:
  * host names or node numbers;
  * job ids or user names;
  * absolute paths;
  * PCI ids or GPU UUIDs.

  `collect.py` does the copy, redacts, and refuses to write residue.
* Commit with `git commit -s`. No AI attribution lines.

## Placeholders

* `<W>`: the handoff checkout (below).
* `<WORK>`: holds `images/`, `src/` and `runs/`, on a file system the compute node sees. It needs about 2 GB per
  run directory, plus the image.
* `<RES>`: a checkout of the results branch, for `collect.py`.

## I0: image

On a node with enroot and about 50 GB free under `<WORK>/images` (no GPU needed):

```bash
enroot import -o <WORK>/images/miles-kimi-k31.sqsh docker://radixark/miles:kimi-k31
```

This is the same image as the item 40 handoff (`h100-k31-40-sglang-20261207`). If it already exists there, link
or copy it to `<WORK>/images/miles-kimi-k31.sqsh` instead of importing again.

The tag's manifest list is `sha256:7b640c2b5ff9744db63c97e3415120edb28fe32a397bda46478dc6228e5b3962` (amd64
`sha256:4a3295266f102ad956ce2c0462875c5566700b6172ca4cb2e3205e86ec29e1b7`). The versions `preflight.py`
checks (`reference/expected_identity.json`) are the identity that counts:

| Component | Expected |
|---|---|
| torch | 2.14.1+cu130, CUDA 13.0 |
| Triton | 3.8.0 |
| Transformer Engine | 2.17.0+miles |
| fla | 0.5.2 |
| Megatron-Core | 0.19.0+eb547f33e |

## M0: Miles source and checkout

The image ships its own Miles. Item 39 is pinned to Miles `e48b55133a`, which goes first on `PYTHONPATH`:

```bash
git clone --filter=blob:none https://github.com/radixark/miles.git <WORK>/src/miles-e48b551
git -C <WORK>/src/miles-e48b551 checkout -q --detach e48b55133a96758c4c3de47a21c4aa14882faa47
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-39-miles-megatron-20261208
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -2 --format='%H %s'
```

## G1: gates on 1 H100

```bash
SB="sbatch <site partition/account/cpu options> --time=01:30:00"
$SB --gres=gpu:1 --export=ALL,W=<W>,WORK=<WORK>,STAGE=g1,TAG=r1 \
  <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/run_stage.sbatch
```

You can also run it by hand inside an existing step of the image. Pin one idle GPU by its `nvidia-smi` index;
the other GPUs of the step may be busy:

```bash
W=<W> WORK=<WORK> TAG=r1 GPUS=<idx> bash <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/stage.sh g1
```

Output goes to `<WORK>/runs/k31-39-g1-<TAG>/`:
* `stage.log`: everything printed;
* `identity.json`: the preflight record;
* `gates/`: the per-arm results and logs;
* `gates.json` and `summary.txt`: the verdict.

What it runs (`scripts/run_kimi_k31_miles_megatron_gates.sh`, the same script as on B200):
1. builds `_C`;
2. runs the GPU op tests and the binding tests (`pytest.log`);
3. runs the logprob-path probe: every Miles logprob path and the three KDA call sites exist and are hooked;
   unbound logprob paths raise;
4. runs 17 fixture arms. Each does one forward and one backward of the Miles Megatron model, plus the loss:
   * policy loss, 4 layers: native, native repeat, passthrough, strict a and b, and strict under `ARITH=v1`
     and under `ARITH=v2` (the earlier contracts);
   * policy loss, 13 layers: native, strict a and b;
   * score-centering loss (the K3.1 recipes' loss), 4 and 13 layers: native, passthrough (4 layers only), and
     strict a and b;
5. times the KDA gated norm at `[49152, 128]`: strict v3, strict v2 and fla, forward and forward + backward
   (`benchmarks/benchmark_kimi_k31_kda_norm.py`);
6. runs the comparisons.

### G1 pass

`summary.txt` ends with `K31_39_G1_PASS`.

| Gate | Pass |
|---|---|
| G1.T | `pytest.log`: 58 passed, no failure or error |
| G1.P | probe `ok`; `kda_recurrence`, `causal_short_conv`, `rms_norm_gated` exist and are hooked |
| G1.A | the 15 gated arms rc=0 (all but the two 13-layer native arms) |
| G1.R | strict a == strict b, bit for bit: logp 0/4096 at 4 and 13 layers, both losses; score-centering selected values 0/528384 |
| G1.N | passthrough == native: logp 0/4096, selected 0/528384 |
| G1.V | `ARITH=v2` strict == `ARITH=v3` strict on the forward: logp 0/4096 (v3 changes only the norm weight's dW) |
| G1.L | readback of every strict arm (see below) |
| G1.D | every arm that ran is finite; the KDA `q/k/v_conv1d` weights FP32 |

The G1.L readback of every v3 strict arm must show:
* `arith v3`, `complete`, `fallback_free`;
* `kda_norm` profile `rmsnorm-gated-sigmoid-cuda-v2`;
* visits equal to the B200 counts, which are fixed by the layer count:
  * 4 layers: `attn_res 8, dsa_topk 1, kda 3, kda_conv 9, kda_norm 3, logp 1, rmsnorm 14, situ_glu 7`;
  * 13 layers: `26, 3, 10, 30, 10, 1, 45, 25`;
* `kda_conv` and `kda_norm` actual `['cuda']`, meaning zero native (fla) calls;
* `kda_conv` entry `weight_float32`;
* exactly one logp visit on `cuda`, through the loss's own entry.

The passthrough arms must show every visit on `native` and not fallback-free. The `ARITH=v1` arm must leave both
KDA groups native and list them as unbound. The `ARITH=v2` arm must show `arith v2`, the same visits, and
`kda_norm` profile `rmsnorm-gated-sigmoid-cuda-v1`.

**Reported, not gates:**
* the two 13-layer native arms and their comparisons;
* the gated-norm latency (B200, same image: forward + backward strict v3 0.717 ms, strict v2 10.702 ms, fla
  0.830 ms);
* whether the norm weight's gradient differs between v2 and v3 (it does; it also differs run to run, like every
  gradient behind the unbound backward kernels);
* native vs native repeat (0/4096 on B200);
* native vs strict and v1 vs v3 (different arithmetic, so the bits differ);
* `dx_mismatched` (backward is not bitwise run to run, even in native Miles: unbound fla, MoE and DSA backward
  kernels);
* per-arm seconds.

B200 summary (code `8a9eb2935`; the head adds only the `profile_id` helper, the op default the binding already
passes explicitly, the bench's GPU time and the 13-layer size knob; 1 B200, 13 layers at 32 experts and 4096
tokens, 24 min including the build):
every gate passes. Strict logp SHAs: 4 layers `99f7f791…`, 13 layers (32 experts) `56dc8991…`. Those are
B200 bits, recorded in `reference/b200-reference.json` for the record only.

## G2 (optional): TP2 and TP4 on 1 x 4 H100

Run it after G1, with the same `<W>`:

```bash
$SB --gres=gpu:4 --time=00:30:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=g2,TAG=r1 \
  <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/run_stage.sbatch
```

The check is `rl_engine.validation.kimi_k31.score_centering_tp_check`, run with `torchrun --standalone` and
`--nproc-per-node` 2, then 4. Each rank holds its vocabulary shard of the same logits. Strict and Miles' own
`selected_log_probs_and_entropy` score 1024 rows × 129 ids with the recipe settings.

`summary.txt` ends with `K31_39_G2_PASS` when, at TP2 and at TP4, all of these hold:
* all ranks give the same logp;
* strict is bitwise run to run (logp and gradient);
* strict is bitwise against strict TP1 (logp and gathered gradient);
* padded ids give 0;
* the readback shows 3 visits of `selected_log_probs_and_entropy` on `cuda`.

Reported, not a gate: the drift of strict vs Miles (B200: logp max 3.8e-6, gradient max 4.9e-4). The
score-centering logp does not involve the gated norm, so v3 does not change this stage.

TP8 does not fit on 4 GPUs per node, and the check does not span nodes. It ran on 8 B200 and is not asked here.

## Return

```bash
python3 <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/collect.py <WORK>/runs/k31-39-g1-r1 <RES>/results/k31-39-g1-r1
python3 <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/collect.py <WORK>/runs/k31-39-g2-r1 <RES>/results/k31-39-g2-r1
```

`collect.py` copies:
* the summary, gates, identity and stage log;
* the build log tail, the pytest log and the probe;
* every comparison;
* each arm's `result.json` and readback.

It copies no `.pt` and no Triton cache. It turns paths into `<RUN>`, `<WORK>`, `<W>` or `<path>`, then scans
for the run's host names, user, job id, PCI ids, GPU UUIDs and absolute paths. On any hit it deletes its output
and exits 2. Report that output instead of editing around it.

Push `<RES>` to `handoff/h100-k31-39-miles-megatron-results-20261208`, including any failed or not-green runs.

## B200 dry run of this handoff

Run from a fresh `git init` checkout of this branch, with item 40's ballast holding each GPU at 78.5 GiB free
(an 80 GB H100):

Code `7f503b458` + this folder's scripts as committed, 1 B200 node, 24 min for both stages including the build.

* Preflight ok (trees, Miles commit, module versions, ninja, pytest).
* G1: `K31_39_G1_PASS`. 58 passed; probe ok; all 17 arms rc=0, the two 13-layer native arms included.
  * 4 layers (64 experts, 4096 tokens): strict vs strict 0/4096, sc selected 0/528,384; v2 vs v3 logp 0/4096;
    native vs passthrough 0/4096; strict logp SHA `99f7f791…`, the same as the B200 gate run.
  * 13 layers (16 experts, 1024 tokens): strict vs strict 0/1024, sc selected 0/132,096; strict logp SHA
    `85ef098e…` (new sizes, so not comparable with the 4096-token SHA).
  * Readback: every v3 strict arm `complete`, `fallback_free`, profile `rmsnorm-gated-sigmoid-cuda-v2`, the
    reference visit counts; the v2 arm `-cuda-v1`; the v1 and passthrough arms as described above.
  * Latency (wall): strict v3 0.741 ms, strict v2 10.923 ms, fla 0.886 ms.
* G2: `K31_39_G2_PASS` (TP2 and TP4 bitwise vs TP1 and run to run).
* `collect.py`: 75 + 10 files, no residue hit.
* Compile caches (Triton, Inductor, XDG) live in a run-unique node-local `/tmp` directory that the stage removes
  at exit: a shared-FS cache races when ranks compile at the same time.
