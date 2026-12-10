# H100 handoff: Kimi-K3.1 strict SGLang rollout, G0-G8 at the PR head (RFC #924 item 40), 1 x 4 H100

A make-up of `handoff/h100-k31-40-sglang-20261208`, which passed on H100 (`K31_40_ALL_PASS`) at
`cd1bbb5db`. Draft PR #1008 has moved since then. This branch runs the same check, unchanged, at the PR's
current head `c81bf5a01`.

## Why

RFC RL-Align/RL-Kernel#924 item 40 (`sglang_rollout_adapter`, draft PR #1008) binds RL-Kernel's strict
operators into Miles' SGLang rollout engine through SGLang's own `SGLANG_EXTERNAL_MODEL_PACKAGE`. No SGLang
or Miles source is changed. Nine seams are bound: KDA recurrence, short conv and gated norm, the MoE router
top-16 of 896, SiTU-GLU, attention-residual bank reads, every language-model RMSNorm, the DSA indexer
top-2048, and the returned logprobs (selected token, output top-128, token-id logprobs).

What changed in the code under test since the H100 run at `cd1bbb5db`:

| Commit | Change | Bits |
|---|---|---|
| `c5f035b7a` | the WS2 logp op gets its per-call host values to the GPU without a host sync | same operators, same arithmetic |
| `84b313ca8` | fewer seam kernels per decode step: the dispatch ledger tallies on the host and adds once per forward; a slimmer KDA conv decode state copy | same operators, same arithmetic |
| `57923ab32` | the ledger's device counters are model buffers, so SGLang keeps them through a weights release / resume without host copy; a snapshot reports a reset as lost counters | ledger bookkeeping only |

None of them has an SM90-only path. On B200 G0-G8 pass at all three. The 1-node and 2-node H100 multi-update
runs of `57923ab32` (row 54's harness) passed too. What has not run on H100 at the head is **this** check: the
nine gates, at TP4, with the independent recompute.

**H100 bits are compared with H100 bits only**, never with B200.

| Stage | What | Hardware | Time (B200) | Limit to ask |
|---|---|---|---|---|
| **I0** | import the Miles Kimi-K3.1 image (46 GB), or reuse it | no GPU, enroot | about 50 min | 3 h |
| **K0** | one `stage.sh` run: build `rl_engine._C` for SM90, 105 unit tests, fixture, 8 SGLang servers, recompute, gates | 1 x 4 H100, exclusive | see the dry run below | 3 h |

K0 needs four idle H100 of one node. There is no multi-node part and no NCCL variable.

No checkpoint is needed. The fixture is the pinned release config cut to 4 decoder layers:
* a dense KDA layer, two MoE KDA layers and one MoE DSA layer;
* original widths, 896 experts, BF16 experts.

SGLang loads it with `--load-format dummy`. The probe then writes deterministic fixture weights through Miles'
weight-update path.

## Tree

The handoff branch's tip is the code under test, draft PR #1008's code (`feat/k31-40-sglang-rollout` at
`c81bf5a01`), plus this folder. The run records the tip's commit as `source_commit` in every readback line.
The scripts are the 12-08 handoff's, with three changes:
* the run directory is `k31-40-g08-<TAG>` (so a `WORK` that still holds the 12-08 runs never collides);
* `collect.py` also writes every IPv4 address as `<ip>`: plain, URL-encoded, or inside an ANSI color code
  (Ray prints the node address in bold, `\x1b[1m<address>\x1b[22m`); the final scan refuses any address left;
* the B200 reference is the gate run at `57923ab32` (same `rl_engine` tree as `c81bf5a01`).

`SGLANG_EXTRA` (in the run script) appends SGLang flags to every server and changes nothing when unset. The
fallback below uses it.

## Rules

* Detached checkout of the handoff tip (`<W>`, below). `git status --porcelain --untracked-files=no` must be
  empty before and after. Change no file.
  * The build writes `build/` and `rl_engine/_C*.so` into `<W>`. Both are untracked; that is expected.
* **Install nothing.** Everything runs inside the imported image. `stage.sh` stops (exit 3) if any of these
  differs:
  * the image identity (torch, CUDA, Triton, SGLang commit, sgl-kernel, Miles commit);
  * `ninja` or `pytest` is missing.
* GPUs idle at start. `stage.sh` exits 96 if a GPU holds more than 1 GiB; that is not a result, rerun with a
  new `TAG`.
* Compile caches are node-local and per run. `stage.sh` creates one fresh `mktemp -d /tmp/k31-40g.XXXXXX`
  and points `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `XDG_CACHE_HOME` there; the directory
  is deleted at exit. Do not set any of these to a shared file system or to a directory another run uses.
* **Report failures as they are.** Change no script, bound or size; the only exception is the memory fallback
  below. Keep a failed run's directory unchanged and rerun only with a new `TAG`.
* Push only the results branch `handoff/h100-k31-40-g08-results-20261210`. No PR, no comment.
* Nothing pushed may contain host names or node numbers, IP addresses, job ids, user names, absolute paths,
  PCI ids or GPU UUIDs. `collect.py` does the copy and refuses to write residue.
* Commit with `git commit -s`. No AI attribution lines.

## I0: image

On a node with enroot and about 50 GB free under `<WORK>/images` (no GPU needed):

```bash
enroot import -o <WORK>/images/miles-kimi-k31.sqsh docker://radixark/miles:kimi-k31
```

If the image already exists from another handoff, reuse it. `stage.sh` checks its identity anyway:

| Component | Expected |
|---|---|
| torch | 2.14.1+cu130, CUDA 13.0 |
| Triton | 3.8.0 |
| SGLang | `35708f76dfb7` |
| sgl-kernel | 0.4.10 |
| Miles | `921999cc037a` |

## K0: the run

Placeholders:
* `<W>`: a new, self-contained checkout of the handoff tip. Use `git init` + fetch, not `git worktree`: a
  worktree's `.git` points into the parent repository, which is not mounted in the container.
* `<WORK>`: holds `images/` and `runs/`. It needs about 200 GB free during the run: the capture files are
  written, recomputed and deleted. The kept run directory is about 3.5 GB.

```bash
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-40-g08-20261210
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -2 --format='%H %s'
SB="sbatch <site partition/account/time options>"
$SB --export=ALL,W=<W>,WORK=<WORK>,TAG=r1 <W>/h100-handoff/k31-40-g08-20261210/scripts/run_tp4.sbatch
```

Inside an existing 4-GPU step of the image, the same works by hand:

```bash
W=<W> WORK=<WORK> TAG=r1 bash <W>/h100-handoff/k31-40-g08-20261210/scripts/stage.sh
```

Output goes to `<WORK>/runs/k31-40-g08-<TAG>/`: `stage.log` (everything printed), `summary.txt` (the
verdict), `gates.json` (the details).

What `stage.sh` does, in order:
1. checks a clean tree, 4 idle GPUs, the image identity, and that `ninja` and `pytest` are present;
2. runs `scripts/kimi_k31_sglang_strict_run.sh` with `TP=4 LAYERS=4` (`ARITH=v3`, the default):
   * builds `_C` in place for SM90;
   * runs the unit tests (`pytest.log`), including the CUDA seam == operator checks, the top-k golden and the
     ledger's release / resume tests;
   * writes the fixture;
   * starts eight SGLang servers one after another on the same flags: native, a native repeat, passthrough,
     strict with decode CUDA graphs, strict eager with capture, `noop_control` eager with capture, and strict /
     native eager for throughput; every server runs `--max-running-requests 16 --max-mamba-cache-size 16`;
   * recomputes every captured call in a separate process;
   * aggregates `gates.json`.

## Pass

`summary.txt` ends with `K31_40_ALL_PASS`: gates G0-G8 true.

| Gate | Pass |
|---|---|
| G0 fixture is live | the weight update changes the prefill logprobs of native, strict graph and strict eager |
| G1 passthrough == native | solo series inside the DSA top-2048 window bitwise equal, before and after the update |
| G2 ledger + provenance | every strict rank (eager and graph): ledger verdict ok (it now also fails on lost counters, `resets` > 0); `side: rollout`, `mode: strict`, `arith: v3`, no override or fallback, `complete: true`; every bound group visited on its requested backend only |
| G3 strict seams bitwise | 0 mismatched captured calls; all required seam x forward-kind x weight-version groups present, including `logp/sample_top` |
| G4 negative control | `noop_control` looks strict in its readback, and the recompute rejects its calls on every seam |
| G5 KDA state continuity | 0 mismatched (layer, slot) step pairs per rank |
| G6 strict graph == eager | solo series inside the DSA window bitwise equal |
| G7 strict top logprobs served | strict graph and eager return width 128, distinct ids, non-increasing values, the sampled token's candidate equal to its logprob bit for bit, and well-formed token-id rows |
| G8 strict decode batch shrink | strict graph: the survivors of a batch where one request stops after 4 of 24 tokens equal the full batch bit for bit (two shrink positions) |

`gates.json` also reports, ungated: the native-vs-native repeat count, the throughput rows, and G8 for native,
passthrough and strict eager. `readback-*/rollout-r*.jsonl` must show 4 ranks per server, `tp.size` 4,
device capability `9.0`, and `ledger.resets` 0 on every line.

**B200 reference** (TP2, same check, code `57923ab32`; `reference/b200-tp2-summary.json`):
* G0-G8 all true; 105 unit tests passed in the image;
* G0: the update changes 7,390 / 7,391 / 7,391 of 7,847 prefill logprobs (native / strict graph / strict eager);
* G3: 40,712 captured calls over the nine seams, 0 mismatched. Per seam: `rmsnorm` 14,336, `attn_res` 8,192,
  `situ_glu` 4,096, `kda` / `kda_conv` / `kda_norm` / `router_top16` 3,072 each, `logp` 1,022, `dsa_topk` 778;
* G4: the recompute rejects calls on every seam (`seams_not_rejected` empty);
* G5: 0 of 5,136 (layer, slot) step pairs per rank;
* G7: 80 generated tokens per strict server, all width 128, no duplicate ids, sorted; 16 sampled candidates
  equal to the returned logprob bit for bit; 16 token-id rows well formed;
* G8: strict graph, native, passthrough and strict eager all pass;
* ledger: 1,870 readback lines, `resets` 0 on all;
* native noise past the window: 129 of 7,847 solo prefill logprobs (native vs native repeat);
* throughput (16 x 128 tokens): native graph 2,853 tok/s, strict graph 2,301, native eager 1,522, strict
  eager 1,273.

At TP4 the call counts are the same per seam and the captures are split over 4 ranks.

**H100 at `cd1bbb5db`** (12-08 handoff, for orientation): `K31_40_ALL_PASS`, 94 unit tests.

## Memory and the one allowed fallback

At TP4 the fixture's weights take about 45 GB per GPU. The default `--mem-fraction-static 0.7` leaves the
rest for the KV / state pool, activations, CUDA graphs and the strict operators' temporaries. The B200 dry
run below emulated an H100's budget.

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
python3 <W>/h100-handoff/k31-40-g08-20261210/scripts/collect.py <WORK>/runs/k31-40-g08-<TAG> \
  <results checkout>/results/k31-40-g08/<TAG> --extra-secret <node name> [--extra-secret <other name>]
```

Pass every node name of the allocation, and any site name that could appear in logs, as `--extra-secret`.
`collect.py` copies gates, recompute reports, the last readback line per rank, the probes (gzip), `env`,
`identity`, `gpu`, `pytest`, `summary`, and the tails of `stage.log` and of every server log that holds an
error. It exits 1 and writes nothing if any residue is left.

Then push `results/k31-40-g08/` to `handoff/h100-k31-40-g08-results-20261210`, adding one line to
`SUMMARY.md`: the `TAG`, the verdict line of `summary.txt`, and the strict-graph tok/s. If it failed, add the
first failing gate or stage and the last lines of its log. Send the redaction check before pushing.

## B200 dry run of this folder

B200, 1 x 4 GPUs, run as above: `git init` + fetch of this branch, `run_tp4.sbatch`'s container step and the
unchanged `stage.sh`. Two differences make it an H100 stand-in:
* a ballast process held each GPU's memory down to 78.5 GiB free, an H100's free memory; `IDLE_MAX_MIB` was
  raised for the ballast;
* `SGLANG_K3_AR_FUSION=0`: SGLang's K3 all-reduce fusion needs NVLink multicast and turns itself on only on
  SM100 / SM103, so an SM90 node takes the regular all-reduce path.

Result at tree `5061d035b` (this branch before this paragraph; same code and scripts):
* `K31_40_ALL_PASS`, G0-G8 true, in 73 min. Tree clean before and after; `IMAGE_IDENTICAL`.
* 105 unit tests passed. The readback shows 4 ranks per server, `tp.size` 4, `arith: v3`, `complete: true`,
  `fallback_free: true`; 4,716 readback lines, `ledger.resets` 0 on all.
* G0: the update changes 7,402 / 7,436 / 7,436 of 7,847 prefill logprobs.
* G3: 81,100 calls, 0 mismatched. G5: 0 of 5,142 pairs per rank.
* Memory per GPU: weights 44.94 GB; 31.5 GB free after loading; KV pool FP8, 8.4 GB, 11.4 M tokens; 23.0 GB
  free after the pool. No fallback needed.
* Throughput (16 x 128): native graph 4,844 tok/s, strict graph 3,424, native eager 1,604, strict eager 1,423.
* Reported, not gated, as in the 12-08 dry run: with the regular all-reduce at TP4, the strict eager server's
  G8 shows 4 of 360 survivor values one ulp apart at each shrink position. The gated strict graph server shows
  none, and neither do native or passthrough. In eager mode the batch really shrinks from 16 to 15 rows; in
  graph mode the pad row keeps the captured 16-row shapes, so the difference comes from a batch-size-dependent
  kernel outside the bound seams. Report the H100 count as it comes.
* `collect.py` on this run: 37 files, scan clean.
