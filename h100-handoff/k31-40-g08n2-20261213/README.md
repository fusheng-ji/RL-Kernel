# H100 handoff: Kimi-K3.1 strict SGLang rollout, G0-G8 at 13 layers on 2 x 4 H100 (RFC #924 item 40)

## Why

RFC RL-Align/RL-Kernel#924 item 40 (`sglang_rollout_adapter`, PR #1008) binds RL-Kernel's strict operators
into Miles' SGLang rollout engine through SGLang's own `SGLANG_EXTERNAL_MODEL_PACKAGE`. No SGLang or Miles
source is changed. Nine seams are bound: KDA recurrence, short conv and gated norm, the MoE router top-16 of
896, SiTU-GLU, attention-residual bank reads, every language-model RMSNorm, the DSA indexer top-2048, and the
returned logprobs (selected token, output top-128, token-id logprobs).

On H100 the nine gates have run at 4 layers only (TP4 on one node, `handoff/h100-k31-40-g08-20261210`,
`K31_40_ALL_PASS` at `c81bf5a01`). 13 layers do not fit one node of 4 H100. This branch runs the same check at
13 layers (10 KDA, 3 DSA) on two nodes.

**H100 bits are compared with H100 bits only**, never with B200.

## Layout: one TP8 engine across both nodes

Every layout over 8 H100 holds about the same weights per GPU: the BF16 fixture's 13 layers take 87.3 GiB per
GPU at TP8 (B200 measurement), and an H100 has 93.6 GiB. Pipeline stages (PP2 x TP4) or expert parallelism
(EP8) move the same bytes around. So the layout is chosen for comparability:

* **TP8 across 2 x 4 H100**, one SGLang engine with `--nnodes 2`. Every rank holds the same shard shapes as
  the B200 13-layer reference (TP8 on one node of 8 B200), the strict seams see the same per-rank shapes,
  and the KDA state slots, the router and the DSA indexer run the same per-rank work. Only the tensor-parallel
  all-reduce crosses the node boundary (NCCL over the inter-node network instead of NVLink only).
* TP4 per node (one engine per node) is not a 13-layer cell: 175 GiB of weights per GPU.

Memory is tight: about 6 GiB per GPU are left after the weights for the KV / state pool, CUDA graphs,
activations, the strict operators' temporaries and the weight-update buckets. Three settings make it fit,
found on one node of 8 B200 held to an H100's free memory (93.0 GiB per GPU, ballast) at TP8 / 13 layers:

| Setting | Why |
|---|---|
| `--mem-fraction-static 0.96` | SGLang keeps `0.04 x 93.6 GiB` = 3.7 GiB outside its static pool |
| `--max-total-tokens 32768` | caps the KV pool (otherwise about 650k tokens, 1.4 GB); the probe never holds more than about 8k tokens at once, so batching is unchanged |
| `SGLANG_LOGPROB_CHUNK_SIZE=256` | rows per prompt-logprob chunk (SGLang default 2048): a 1024-token prefill chunk's vocab-wide FP32 logits buffer is 640 MiB |

Without the last two, the prompt-logprob logits run out of memory at fractions 0.94, 0.95 and 0.96, in native
SGLang as well as strict mode. With all three, a strict graph server and a native graph server each pass the
fixture load, every probe, both weight updates and the 16 x 128 throughput round. Every server of the run gets
the same settings, and H100 bits are compared with H100 bits only, so the gates are unaffected. The smaller
pool and the 256-row logprob chunks change how SGLang schedules the probe a little, so the call counts per seam
differ slightly from the one-node B200 reference (`logp` most); the 2-node dry run below has the counts to
expect.

## Tree

The handoff branch's tip is PR #1008's code at `42c212814` (`feat/k31-40-sglang-rollout`), one harness commit,
and this folder:

* `rl_engine/`, `csrc/`, `setup.py` equal `42c212814`'s: the code under test is the PR head.
* The harness commit changes `scripts/kimi_k31_sglang_strict_check.py` and
  `scripts/kimi_k31_sglang_strict_run.sh` only, and only for several nodes. On one node they run the same
  steps with the same flags as before:
  * `--nnodes 2 --node-rank <k> --dist-init-addr <node 0>` on every server; node 1 starts its half of each
    server in the same order (`check.py follow`), with the same environment, readback and capture directories.
  * The weight-update session (the fixture's first load and the update under test) sends one serialized
    `flattened_bucket` per TP rank, made on that rank's own GPU (same seeds, same bits), as in Miles' own
    colocated update. A short-lived child process on each node (`serve-bucket`) makes them and exits after the
    update. Two reasons: a CUDA IPC handle opens only on its own node, and a rank that opens another GPU's
    handle creates a CUDA context on that GPU. With one shared bucket on GPU 0, the seven other ranks' contexts
    ran GPU 0 out of memory on the H100 budget.
  * `RECOMPUTE_EACH=1` recomputes the strict captures right after the strict eager server and the control's
    right after the control server, so only one server's captures are on disk at a time (13 layers at TP8:
    about 1.6 TB per capture server).
  * A unit test covers the server command per node and the per-rank buckets.
* Capture files are named by process id. The stage checks that the 8 ranks of every capture server have 8
  distinct process ids (`pids.txt`); a collision is `K31_40_PID_COLLISION`, not a result.

## Rules

* Detached checkout of the handoff tip (`<W>`, below), on a file system both nodes see. `git status
  --porcelain --untracked-files=no` must be empty before and after. Change no file.
  * The build writes `build/` and `rl_engine/_C*.so` into `<W>`. Both are untracked; that is expected.
* **Install nothing.** Everything runs inside the imported image. `stage.sh` stops (exit 3) on either node if
  the image identity (torch, CUDA, Triton, SGLang commit, sgl-kernel, Miles commit) differs, or if `ninja` or
  `pytest` is missing.
* **Two whole nodes, four idle H100 each.** `run_2x4.sbatch` asks for exclusive nodes. `stage.sh` exits 96 if
  a GPU holds more than 1 GiB; that is not a result, rerun with a new `TAG`.
* The nodes must reach each other on one interface: `stage.sh` takes the default route's interface (found in Python: the image has no `ip` tool) and pins
  `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` to it (`NCCL_RUNTIME_CONNECT=0`, as in the row 54 2-node runs on
  these nodes). If that is not the right one, pass `IFNAME=<interface>`.
* Compile caches are node-local and per run: one fresh `mktemp -d /tmp/k31-40n.XXXXXX` per node, deleted at
  exit. Do not point `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` or `XDG_CACHE_HOME` at a shared
  file system.
* **Report failures as they are.** Change no script, bound or size; the only exception is the memory fallback
  below. Keep a failed run's directory unchanged and rerun only with a new `TAG`.
* Push only the results branch `handoff/h100-k31-40-g08n2-results-20261213`. No PR, no comment.
* Nothing pushed may contain host names or node numbers, IP addresses, job ids, user names, absolute paths,
  PCI ids or GPU UUIDs. `collect.py` does the copy and refuses to write residue.
* Commit with `git commit -s`. No AI attribution lines.

## I0: image

The Miles Kimi-K3.1 image of the earlier item 40 handoffs (`radixark/miles:kimi-k31`, 46 GB). Reuse it; both
nodes must read it. `stage.sh` checks its identity on each node:

| Component | Expected |
|---|---|
| torch | 2.14.1+cu130, CUDA 13.0 |
| Triton | 3.8.0 |
| SGLang | `35708f76dfb7` |
| sgl-kernel | 0.4.10 |
| Miles | `921999cc037a` |

## K0: the run

Placeholders:
* `<W>`: a new, self-contained checkout of the handoff tip (`git init` + fetch, not `git worktree`: the
  container does not mount the parent repository), on a file system both nodes see.
* `<WORK>`: holds `images/` and `runs/`, seen by both nodes. It needs about **1.8 TB free** during the run (one
  capture server's files at a time, deleted as the recompute checks them). The kept run directory is about 4 GB.

```bash
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-40-g08n2-20261213
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -3 --format='%H %s'
SB="sbatch <site partition/account options> --time=10:00:00"   # B200 dry run: 3 h; expect 5-7 h on H100
$SB --export=ALL,W=<W>,WORK=<WORK>,TAG=r1 <W>/h100-handoff/k31-40-g08n2-20261213/scripts/run_2x4.sbatch
```

Output goes to `<WORK>/runs/k31-40-g08n2-<TAG>/`: `stage-node0.log` and `stage-node1.log`, `summary.txt` (the
verdict), `gates.json` (the details), `pids.txt`.

What `stage.sh` does, on each node:
1. checks a clean tree, 4 idle GPUs, the image identity, `ninja` and `pytest`; finds the interface; node 0
   waits until node 1 is ready (or stops if node 1 failed its checks);
2. node 0 runs `scripts/kimi_k31_sglang_strict_run.sh` with `TP=8 LAYERS=13 NNODES=2` (`ARITH=v3`):
   * builds `_C` in place for SM90; runs the unit tests (`pytest.log`); writes the 13-layer fixture;
   * starts eight SGLang servers one after another, each a TP8 engine over both nodes, on the same flags:
     native, a native repeat, passthrough, strict with decode CUDA graphs, strict eager with capture,
     `noop_control` eager with capture, strict / native eager for throughput; every server runs
     `--max-running-requests 16 --max-mamba-cache-size 16 --mem-fraction-static 0.96 --max-total-tokens 32768`,
     with `SGLANG_LOGPROB_CHUNK_SIZE=256`;
   * recomputes the captured calls after each capture server; aggregates `gates.json`;
3. node 1 runs the same script as a follower: it starts its half of each server, serializes the weight-update
   buckets on its own GPUs, stops each server when node 0 stops it and waits until its GPUs are free.

## Pass

`summary.txt` ends with `K31_40_N2_ALL_PASS`: gates G0-G8 true and distinct process ids.

| Gate | Pass |
|---|---|
| G0 fixture is live | the weight update changes the prefill logprobs of native, strict graph and strict eager |
| G1 passthrough == native | solo series inside the DSA top-2048 window bitwise equal, before and after the update |
| G2 ledger + provenance | every strict rank (eager and graph), all 8: ledger verdict ok (`resets` 0); `side: rollout`, `mode: strict`, `arith: v3`, no override or fallback, `complete: true`; every bound group visited on its requested backend only |
| G3 strict seams bitwise | 0 mismatched captured calls; all required seam x forward-kind x weight-version groups present |
| G4 negative control | `noop_control` looks strict in its readback, and the recompute rejects its calls on every seam |
| G5 KDA state continuity | 0 mismatched (layer, slot) step pairs per rank |
| G6 strict graph == eager | solo series inside the DSA window bitwise equal |
| G7 strict top logprobs served | width 128, distinct ids, non-increasing values, the sampled token's candidate equal to its logprob bit for bit, well-formed token-id rows |
| G8 strict decode batch shrink | strict graph: the survivors of a batch where one request stops after 4 of 24 tokens equal the full batch bit for bit (two shrink positions) |

`readback-*/rollout-r*.jsonl` must show 8 ranks per server (ranks 0-3 on node 0, 4-7 on node 1), `tp.size` 8,
device capability `9.0`, and `ledger.resets` 0 on every line.

**B200 reference** (TP8 on one node of 8 B200, 13 layers, code `c81bf5a01`, the same `rl_engine` tree;
`reference/b200-tp8-l13-summary.json`):
* G0-G8 all true; 105 unit tests passed;
* G0: the update changes 7,486 / 7,459 / 7,459 of 7,847 prefill logprobs (native / strict graph / strict eager);
* G3: 526,448 captured calls, 0 mismatched. Per seam: `rmsnorm` 183,240, `attn_res` 105,872, `situ_glu`
  52,936, `router_top16` 48,864, `kda` / `kda_conv` / `kda_norm` 40,720 each, `dsa_topk` 9,312, `logp` 4,064;
* G5: 0 of 17,120 (layer, slot) step pairs per rank;
* G7: 80 generated tokens per strict server; 16 sampled candidates equal the returned logprob bit for bit;
* G8: 0 on all four servers, strict eager included;
* ledger: 9,392 readback lines, `resets` 0 on all;
* native noise past the window: 632 of 7,847 solo prefill logprobs (native vs native repeat);
* throughput (16 x 128 tokens): native graph 2,303 tok/s, passthrough 2,317, strict graph 1,498, native eager
  616, strict eager 481.

That reference ran without the memory settings above; for the counts to expect on 2 x 4, see the dry run
below. The captures are split over 8 ranks on two nodes.

## Memory and the one allowed fallback

If `r1` fails on memory and nothing else, run once more with a new `TAG` and the matching fallback:

| Symptom in the first failing `server-*.log` (either node) | Rerun |
|---|---|
| startup refuses the pool ("Not enough memory", negative `max_total_num_tokens`) | `TAG=r2,MEMFRAC=0.97` |
| `CUDA out of memory` / `OutOfMemoryError` during prefill, decode or graph capture, or in `serve-bucket` | `TAG=r2,LOGPROB_CHUNK=128` |

Report both runs. Any other failure: no rerun, report it.

## Return

On the host, not in the container (so user and host names are the real ones):

```bash
python3 <W>/h100-handoff/k31-40-g08n2-20261213/scripts/collect.py <WORK>/runs/k31-40-g08n2-<TAG> \
  <results checkout>/results/k31-40-g08n2/<TAG> --extra-secret <node 0 name> --extra-secret <node 1 name> \
  [--extra-secret <other name>]
```

Pass both node names, and any site name that could appear in logs, as `--extra-secret`. `collect.py` copies
gates, recompute reports, the last readback line per rank, the probes (gzip), `env`, per-node `identity` and
`gpu`, `pids`, `pytest`, `summary`, the tails of both stage logs and of every server log (either node) that holds
an error. It exits 1 and writes nothing if any residue is left.

Then push `results/k31-40-g08n2/` to `handoff/h100-k31-40-g08n2-results-20261213`, adding one line to
`SUMMARY.md`: the `TAG`, the verdict line of `summary.txt`, and the strict-graph tok/s. If it failed, add the
first failing gate or stage and the last lines of its log. Send the redaction check before pushing.

## B200 dry run of this folder

Two nodes of 4 B200 each ran this folder's `run_2x4.sbatch` and `stage.sh` unchanged, held to the H100's
budget:

* a ballast process per GPU leaves 93.0 GiB free (an idle H100's free memory);
* `MEMFRAC=0.979`, which reserves the same 3.7 GiB outside the static pool on a 178 GiB B200 as 0.96 does on
  an H100 (`1 - 0.04 x 93.6 / 178.4`); `KV_TOKENS` and `LOGPROB_CHUNK` at their defaults;
* `SGLANG_K3_AR_FUSION=0` (no NVLS all-reduce fusion, as on H100).

Result: `K31_40_N2_ALL_PASS`, G0-G8 all true, `PIDS_OK` for all three capture servers (8 ranks, 8 distinct
process ids), `collect.py` scan clean, both nodes `rc=0`. Wall time 3 h 02 min, of which the strict and control
recomputes took about 2 h 20 min.

| | value |
|---|---|
| G3 strict calls / mismatched | 528,168 / 0 |
| per seam | rmsnorm 183,600, attn_res 106,080, situ_glu 53,040, router_top16 48,960, kda / kda_conv / kda_norm 40,800 each, dsa_topk 9,336, logp 4,752 |
| G4 control calls / mismatched (must be > 0) | 530,176 / 244,392 |
| tok/s native graph, passthrough, strict graph | 1574.4, 1582.2, 1097.9 |
| tok/s native eager, strict eager | 471.1, 345.5 |

Expect H100 to take longer: the recomputes run on node 0 only, and H100 is slower than B200, so budget
5-7 hours. Throughput across the two nodes crosses the inter-node network on every all-reduce, so it is lower
than the one-node B200 reference; H100 numbers are informational and not compared with these.
