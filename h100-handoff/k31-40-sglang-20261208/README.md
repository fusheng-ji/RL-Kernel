# H100 handoff: Kimi-K3.1 strict SGLang rollout adapter at TP4 (RFC #924 item 40), 1 x 4 H100

This replaces `handoff/h100-k31-40-sglang-20261207` (not run). The code under test has changed since then:
* every contract operator group is bound, under `ARITH=v3`;
* strict top-k and token-id logprobs are served;
* a decode bug is fixed (below).

Use this branch only.

## Why

RFC RL-Align/RL-Kernel#924 item 40 (`sglang_rollout_adapter`, draft PR #1008) binds RL-Kernel's strict
operators into Miles' SGLang rollout engine through SGLang's own `SGLANG_EXTERNAL_MODEL_PACKAGE`. No SGLang
or Miles source is changed.

Nine seams are bound:

| Seam | Operator |
|---|---|
| KDA recurrence / short conv / gated norm | `kda_decode_`, `kda_short_conv(_decode_)`, `rmsnorm_gated_cuda` |
| MoE router top-16 of 896 | `k31_gate_logits` + `k31_route_topk_cuda` |
| SiTU-GLU | `situ_glu` |
| attention-residual bank reads | `attn_res_mix` |
| every language-model RMSNorm | `rmsnorm_forward` |
| DSA indexer top-2048 | `dsa_topk_select` |
| returned logprobs | WS2 `CudaVocabParallelLogprobOp`; top-k by `stable_topk_per_row_out` |

The returned logprobs cover:
* the selected token;
* since this round, the output-token **top-128** (Miles' score-centering request);
* token-id logprobs.

Every forward reports a per-rank dispatch ledger. An independent recompute checks every captured seam call
bit for bit. On B200 (TP2, 4 layers) all nine gates G0-G8 pass.

**The decode bug fixed in this round.** A CUDA-graph pad row carries SGLang's pad slot `-1`.
* The strict KDA short-conv decode seam read and wrote `pool[-1]`, which is the last live slot of the state
  pool.
* A request holding that slot got a wrong conv state after the batch shrank below its graph bucket, for example
  when another request finished early.
* Pad rows now never touch a live slot.

Gate **G8** reproduces the shrink: one request of a 16-request batch stops after 4 tokens, and the survivors
must equal the no-shrink run bit for bit. On B200 G8 fails on the old code and passes on the fix.

This handoff runs the **same check on Hopper (SM90) at TP4**. None of the bound operators has an SM90-only
path; they are built for the visible GPU. The point is that the binding, its evidence and the recompute
hold on H100. **H100 bits are compared with H100 bits only**, never with B200.

| Stage | What | Hardware | Time (B200) | Limit to ask |
|---|---|---|---|---|
| **I0** | import the Miles Kimi-K3.1 image (46 GB) | no GPU, enroot | about 50 min | 3 h |
| **K0** | one `stage.sh` run: build `rl_engine._C` for SM90, 94 unit tests, fixture, 8 SGLang servers, recompute, gates | 1 x 4 H100, exclusive | 40 min (TP2) | 3 h |

K0 needs four idle H100 of one node. A 2 x 4 allocation can run K0 on node-a and other work on node-b. There is
no multi-node part and no NCCL variable.

No checkpoint is needed. The fixture is the pinned release config cut to 4 decoder layers:
* a dense KDA layer, two MoE KDA layers and one MoE DSA layer;
* original widths, 896 experts, BF16 experts.

SGLang loads it with `--load-format dummy`. The probe then writes deterministic fixture weights through Miles'
weight-update path.

## Tree

The handoff branch's tip is the code under test, draft PR #1008's code (`feat/k31-40-sglang-rollout` at
`cd1bbb5db`), plus this folder. The run records the tip's commit as `source_commit` in every readback line.

`SGLANG_EXTRA` (in the run script) appends SGLang flags to every server and changes nothing when unset. The
fallback below uses it.

## Rules

* Detached checkout of the handoff tip (`<W>`, below). `git status --porcelain --untracked-files=no` must be empty before and
  after. Change no file.
  * The build writes `build/` and `rl_engine/_C*.so` into `<W>`. Both are untracked; that is expected.
* **Install nothing.** Everything runs inside the imported image. `stage.sh` stops (exit 3) if any of these
  differs:
  * the image identity (torch, CUDA, Triton, SGLang commit, sgl-kernel, Miles commit);
  * `ninja` or `pytest` is missing.
* GPUs idle at start. `stage.sh` exits 96 if a GPU holds more than 1 GiB; that is not a result, rerun with a
  new `TAG`.
* Compile caches are node-local and per run. `stage.sh` creates one fresh `mktemp -d /tmp/k31-40.XXXXXX` and
  points everything there:
  * `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `XDG_CACHE_HOME`;
  * the directory is deleted at exit.

  Do not set any of these to a shared file system or to a directory another run uses: concurrent compiles there
  lose `.cubin` / `.llir` files.
* **Report failures as they are.** Change no script, bound or size; the only exception is the memory fallback
  below. Keep a failed run's directory unchanged and rerun only with a new `TAG`.
* Push only the results branch `handoff/h100-k31-40-sglang-results-20261208`. No PR, no comment.
* Redaction as before. Nothing pushed may contain:
  * host names or node numbers;
  * job ids, user names or absolute paths;
  * PCI ids or GPU UUIDs.

  `collect.py` does the copy and refuses to write residue.
* Commit with `git commit -s`. No AI attribution lines.

## I0: image

On a node with enroot and about 50 GB free under `<WORK>/images` (no GPU needed):

```bash
enroot import -o <WORK>/images/miles-kimi-k31.sqsh docker://radixark/miles:kimi-k31
```

The tag's manifest list is `sha256:7b640c2b5ff9744db63c97e3415120edb28fe32a397bda46478dc6228e5b3962` (amd64
`sha256:4a3295266f102ad956ce2c0462875c5566700b6172ca4cb2e3205e86ec29e1b7`, last updated 2026-11-04). The B200
reference ran in this image. The commits and versions `stage.sh` checks are the identity that counts:

| Component | Expected |
|---|---|
| torch | 2.14.1+cu130, CUDA 13.0 |
| Triton | 3.8.0 |
| SGLang | `35708f76dfb7` |
| sgl-kernel | 0.4.10 |
| Miles | `921999cc037a` |

If the image already exists from another handoff, reuse it. `stage.sh` checks it anyway.

## K0: the run

Placeholders:
* `<W>`: a new, self-contained checkout of the handoff tip. Use `git init` + fetch, not `git worktree`: a
  worktree's `.git` points into the parent repository, which is not mounted in the container, so the tree
  checks in `stage.sh` would fail.
* `<WORK>`: holds `images/` and `runs/`. It needs about 200 GB free during the run: the capture files are
  written, recomputed and deleted. The kept run directory is about 3.5 GB: two matching and two mismatching
  captures per seam and group stay for inspection.

```bash
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-40-sglang-20261208
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -2 --format='%H %s'
SB="sbatch <site partition/account/time options>"
$SB --export=ALL,W=<W>,WORK=<WORK>,TAG=r1 <W>/h100-handoff/k31-40-sglang-20261208/scripts/run_tp4.sbatch
```

Inside an existing 4-GPU step of the image, the same works by hand:

```bash
W=<W> WORK=<WORK> TAG=r1 bash <W>/h100-handoff/k31-40-sglang-20261208/scripts/stage.sh
```

Output goes to `<WORK>/runs/k31-40-tp4-<TAG>/`:
* `stage.log`: everything printed;
* `summary.txt`: the verdict;
* `gates.json`: the details.

What `stage.sh` does, in order:
1. checks a clean tree, 4 idle GPUs, the image identity, and that `ninja` and `pytest` are present;
2. runs `scripts/kimi_k31_sglang_strict_run.sh` with `TP=4 LAYERS=4` (`ARITH=v3`, the default):
   * builds `_C` in place for SM90;
   * runs the unit tests (`pytest.log`), including the CUDA seam == operator checks and the top-k golden;
   * writes the fixture;
   * starts eight SGLang servers one after another on the same flags: native, a native repeat, passthrough,
     strict with decode CUDA graphs, strict eager with capture, `noop_control` eager with capture, and strict /
     native eager for throughput;
     * every server runs `--max-running-requests 16 --max-mamba-cache-size 16`, so a full batch holds every
       state slot and the shrink probe (G8) reaches the last one;
   * recomputes every captured call in a separate process;
   * aggregates `gates.json`.

## Pass

`summary.txt` ends with `K31_40_ALL_PASS`: gates G0-G8 true.

| Gate | Pass |
|---|---|
| G0 fixture is live | the weight update changes the prefill logprobs of native, strict graph and strict eager |
| G1 passthrough == native | solo series inside the DSA top-2048 window bitwise equal, before and after the update |
| G2 ledger + provenance | every strict rank (eager and graph): ledger verdict ok; `side: rollout`, `mode: strict`, `arith: v3`, no override or fallback, `complete: true`; every bound group visited on its requested backend only |
| G3 strict seams bitwise | 0 mismatched captured calls; all required seam x forward-kind x weight-version groups present, including `logp/sample_top` (top-128 ids and values recomputed with the PyTorch golden) |
| G4 negative control | `noop_control` looks strict in its readback, and the recompute rejects its calls on every seam |
| G5 KDA state continuity | 0 mismatched (layer, slot) step pairs per rank |
| G6 strict graph == eager | solo series inside the DSA window bitwise equal |
| G7 strict top logprobs served | strict graph and eager return width 128, distinct ids, non-increasing values, the sampled token's candidate equal to its logprob bit for bit, and well-formed token-id rows |
| G8 strict decode batch shrink | strict graph: the survivors of a batch where one request stops after 4 of 24 tokens equal the full batch bit for bit (two shrink positions) |

* `gates.json` also reports more, none of it gated:
  * the native-vs-native repeat count (SGLang's own noise past the DSA window and across batch composition);
  * the throughput rows;
  * G8 for native, passthrough and strict eager.
* `readback-*/rollout-r*.jsonl` must show 4 ranks per server, with `tp.size` 4 and device capability `9.0`.

**B200 reference** (TP2, same check at the same code; `reference/b200-tp2-summary.json`):
* G0-G8 all true; 94 unit tests passed in the image;
* G0: the update changes 7,392 / 7,391 / 7,391 of 7,847 prefill logprobs (native / strict graph / strict eager);
* G3: 40,790 captured calls over the nine seams, 0 mismatched. Per seam: `rmsnorm` 14,364, `attn_res` 8,208,
  `situ_glu` 4,104, `kda` / `kda_conv` / `kda_norm` / `router_top16` 3,078 each, `logp` 1,024 (sampled,
  top-128 and prompt), `dsa_topk` 778;
* G4: the recompute rejects calls on every seam (`seams_not_rejected` empty);
* G5: 0 of 5,136 (layer, slot) step pairs per rank;
* G7: 80 generated tokens per strict server, all width 128, no duplicate ids, sorted; 16 greedy tokens are
  candidates, each candidate value equal to the returned logprob bit for bit; 16 token-id rows well formed;
* G8: strict graph 0 of 360 survivor values differ at either shrink position; native, passthrough and strict
  eager 0 too;
* native noise past the window: 138 of 7,847 solo prefill logprobs (native vs native repeat);
* throughput (16 x 128 tokens): native graph 2,777 tok/s, strict graph 1,646, native eager 1,581, strict
  eager 1,141.

At TP4 the call counts are the same per seam and the captures are split over 4 ranks.

## Memory and the one allowed fallback

At TP4 the fixture's weights take about 45 GB per GPU. The default `--mem-fraction-static 0.7` of an 80 GB card
leaves the rest for:
* the KV / state pool;
* activations, CUDA graphs and the strict operators' temporaries.

The B200 dry run below emulated exactly this budget.

If `r1` fails on memory and nothing else, run once more with a new `TAG` and the matching fallback:

| Symptom in the first failing `server-*.log` | Rerun |
|---|---|
| startup refuses the pool ("Not enough memory", negative `max_total_num_tokens`) | `TAG=r2 SGLANG_EXTRA="--mem-fraction-static 0.8"` |
| `CUDA out of memory` / `OutOfMemoryError` during prefill, decode or graph capture | `TAG=r2 SGLANG_EXTRA="--mem-fraction-static 0.62"` |

Pass it as `--export=ALL,W=<W>,WORK=<WORK>,TAG=r2,SGLANG_EXTRA="--mem-fraction-static 0.62"`. Report both
runs. Any other failure: no rerun, report it.

## Return

On the host, not in the container (so user and host names are the real ones), for each run:

```bash
python3 <W>/h100-handoff/k31-40-sglang-20261208/scripts/collect.py <WORK>/runs/k31-40-tp4-<TAG> \
  <results checkout>/results/k31-40/<TAG> --extra-secret <node name> [--extra-secret <other name>]
```

Pass every node name of the allocation, and any site name that could appear in logs, as `--extra-secret`.
`collect.py` copies:
* gates, recompute reports, the last readback line per rank, the probes (gzip);
* `env`, `identity`, `gpu`, `pytest`, `summary`;
* the tail of `stage.log` and of every server log that holds an error.

It exits 1 and writes nothing if any residue is left.

Then push `results/k31-40/` to `handoff/h100-k31-40-sglang-results-20261208`, adding one line to `SUMMARY.md`:
* the `TAG`;
* the verdict line of `summary.txt`;
* the strict-graph tok/s.

If it failed, add the first failing gate or stage and the last lines of its log. Send the redaction check before
pushing.

## B200 dry run of this folder

B200, 1 x 4 GPUs, run exactly as above: `git init` + fetch of this branch, `run_tp4.sbatch`'s container
step and the unchanged `stage.sh`. Two differences make it an H100 stand-in:
* a ballast process held each GPU's memory down to 78.5 GiB free, an H100's free memory; `IDLE_MAX_MIB` was
  raised for the ballast;
* `SGLANG_K3_AR_FUSION=0`. SGLang's K3 all-reduce fusion needs NVLink multicast and turns itself on only on
  SM100 / SM103. An SM90 node without NVSwitch takes the regular all-reduce path, and so did this run.
  K3.1 has no other multicast requirement: with fusion off, SGLang falls back by itself.

Result at tree `55427030a` (this branch before the README was filled in; same code):
* `K31_40_ALL_PASS`, G0-G8 true, in 42 min. Tree clean before and after.
* 94 unit tests passed. The readback shows 4 ranks per server, `tp.size` 4, `arith: v3`, `complete: true`,
  `fallback_free: true`.
* G3: 81,268 calls, 0 mismatched.
* Memory per GPU:
  * weights 44.94 GB;
  * 31.5 GB free after loading;
  * KV pool FP8, 8.4 GB, 11.4 M tokens;
  * 21.9 GB free after the pool.
* No fallback needed.
* Throughput (16 x 128): native graph 4,811 tok/s, strict graph 2,103, native eager 1,705, strict eager 1,282.
* Reported, not gated: at TP4 with the regular all-reduce, the strict eager server's G8 shows 4 of 360 survivor
  values one ulp apart at each shrink position. The gated strict graph server shows none, and neither do native
  or passthrough.
  * In eager mode the batch really shrinks from 16 to 15 rows. In graph mode the pad row keeps the captured
    16-row shapes.
  * So the eager difference comes from a batch-size-dependent kernel outside the bound seams: the dense or
    expert GEMMs, or the all-reduce. Which one is not isolated.
  * At TP2 with the fusion on, strict eager shows 0. Report the H100 count as it comes.
