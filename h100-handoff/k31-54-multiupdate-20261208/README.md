# H100 handoff: Kimi-K3.1 multi-update strict run (RFC #924 row 54), 2 x 4 H100

## Why

RFC RL-Align/RL-Kernel#924 row 54 (`cuda_multiupdate_strict`) runs real Miles LoRA updates of Kimi-K3.1:
* the Megatron trainer, with item 39's strict operators (draft PR #1003);
* the SGLang rollout, with item 40's strict operators (draft PR #1008).

The run streams the adapter to the rollout after every update. At every step it records:
* the adapter digest each SGLang rank installed, against the one the trainer streamed (SHA-256 per tensor);
* the selected-token logprob of every response token from the rollout, against the trainer's independent
  same-version recompute;
* the #979 shard audit (LoRA elements changed, frozen base digest unchanged).

`rl_engine.validation.kimi_k31.multiupdate_evidence` turns that into `row54/report.json`. It also runs the
#993 multi-update checker, which accepts a run only if every rollout ran on the policy the trainer had just
streamed. Two negative controls check that the evidence catches a rollout that serves an older adapter: a
stale adapter, and a skipped sync. Their lag is reported separately from kernel mismatch.

On 8 B200 per node, row 54's runs on 1 and 2 nodes pass the policy-identity gates below (C.U, C.P, C.R, C.K)
and both controls (N.*), at 4 and 13 layers. The 13-layer score-centering cell on the pinned #1008 head (S3)
has not run on B200: strict SGLang served top-128 logprobs only from that head on, and its B200 run was
cancelled for this handoff. This handoff runs everything on **Hopper (SM90)** with 4 GPUs per node.

**H100 bits are compared with H100 bits only.** The trainer and the rollout are not bitwise equal yet, on any
GPU: dense GEMMs, the MXFP4 experts and MLA/DSA attention are still native on both sides (items 09, 10/22,
14, 15/17/19, 20, 26). So the gates check the **policy identity** and the evidence chain, not logprob bits.
The logprob gap is reported per step.

| Stage | What | Hardware | Time on 8 B200 per node | Limit to ask |
|---|---|---|---|---|
| **I0** | the Miles Kimi-K3.1 image (46 GB); the item 39 handoff already imported it | no GPU | - | - |
| **M0** | Miles at `e48b551` (the item 39 handoff's clone), K3.1 tokenizer files, the checkout | no GPU | 5 min | 15 min |
| **F0** | build `_C`; write the 4- and 13-layer synthetic fixtures (252 GB) | 1 node, 1 GPU | 10 min + build | 1 h |
| **S1** | 4 layers, strict and native, 10 updates each | 1 node x 4 GPU | 2 x 18 min | 3 h |
| **S2** | 4 layers, strict, stale-adapter and skipped-sync controls, 4 updates each | 1 node x 4 GPU | 2 x 8 min | 1 h 30 |
| **S3** | 13 layers, strict and native, 3 updates each, score-centering loss | 1 node x 4 GPU | 2 x 22 min | 4 h |
| **S3N2** | S3's cells on the B200 13-layer layout: trainer TP8 / EP8, one rollout engine of TP8 across both nodes | 2 nodes x 4 GPU | 2 x 22 min | 4 h |
| **S4** | 4 layers, strict, 10 updates, trainer DP2 x TP4, one rollout engine per node | 2 nodes x 4 GPU | 40 min | 3 h |

The B200 times are from row 54's own runs on 8 B200 per node (TP8), each cell including Miles and SGLang
start-up. On 4 H100 per node every GPU holds twice the weights and does twice the work, so the limits allow
about 3x to 5x.

Order with two nodes `a` and `b`: F0 on `a`; then S1 on `a` and S3 on `b` at the same time; then S2 on
either; then S4 on both. All stages use the same `<W>` and `<WORK>`, which both nodes must see.
S3N2 replaces S3 after S3 failed twice on one node (see "S3 on two nodes (r3)" below); r4 reruns S3N2 with
the ledger fix (see "S3N2 rerun (r4)"); r5 reruns it on #1008's own version of that fix (see "S3N2 on #1008's
ledger (r5)").

## Tree

`<W>` is the handoff branch's tip. Its parent is the code under test:
* row 54's harness (runner, observers, evidence builder, charts);
* merged with #1003 at `7f503b458` (`ARITH=v3`);
* merged with #1008's last head `d651e280e` (r5 on; r1-r4 ran on `4577efc9b`): every contract group bound in
  SGLang, a strict top-k logprob path for
  score centering, and the `kda_conv` decode fix (CUDA-graph pad rows no longer touch a live request's conv
  state).

This folder only adds the runbook and its scripts. `preflight.py` checks that the trees of `rl_engine/`,
`scripts/`, `csrc/` and `setup.py` equal the head's.

## Rules

* **Use a new, self-contained checkout.** Create `<W>` with `git init` + fetch, not `git worktree`: the
  container does not mount the parent repository. Before and after, `git status --porcelain
  --untracked-files=no` must be empty. Change no file.
  * The build writes `build/` and `rl_engine/_C*.so` into `<W>`. Both are untracked; that is expected.
* **Install nothing.** Everything runs inside the imported image. `preflight.py` stops the stage with exit 3
  if any of these differs:
  * the code trees;
  * the Miles commit;
  * torch, CUDA, Triton, Transformer Engine, fla, Megatron-Core or SGLang.
* **Whole nodes, GPUs idle at start.** `run_stage.sbatch` asks for exclusive nodes. Every visible GPU must hold
  less than 1 GiB, and S1-S4 need exactly 4 GPUs per node. Otherwise the stage exits 96. That is not a result:
  rerun with a new `TAG`.
  * Each stage starts its own Ray cluster and runs `ray stop --force` first and last. Do not share a node
    with another Ray job.
* **Report failures as they are.** Change no script, bound or size. Keep a failed run's directory unchanged
  and rerun only with a new `TAG`. Out of memory is a result: report it.
* **A dead SGLang scheduler ends its cell early.** The stage checks each cell's log every 30 s. When an
  SGLang scheduler dies (`Scheduler hit an exception`), the stage saves the matching lines to
  `<cell>.failfast`, stops the Ray job, waits for the GPUs to free, and moves on to the next cell with
  `rc 97` in `<cell>.rc`. Without this, Miles retries `/generate` until `CELL_TIMEOUT` (3 h). It is a
  result: report it with `<cell>.failfast`.
* **2-node only (S3N2, S4):** the stage sets `NCCL_RUNTIME_CONNECT=0` and pins `NCCL_SOCKET_IFNAME` and
  `GLOO_SOCKET_IFNAME` to `IFNAME`. Pass the interface both nodes reach each other on (`IFNAME=<if>`); the
  default is the interface of the default route. In S4 no tensor-parallel group spans the two nodes; in S3N2
  the trainer's TP8 group and the rollout engine both span them.
* Compile caches (Triton, Inductor, XDG) and `TMPDIR` live in a run-unique node-local `/tmp` directory that the
  stage removes at exit: a shared-FS cache races when ranks compile at the same time.
* **Push only** the results branch `handoff/h100-k31-54-multiupdate-results-20261208`. No PR, no comment.
* **Redaction as before.** Nothing pushed may contain:
  * host names, node numbers or IP addresses;
  * job ids or user names;
  * absolute paths;
  * PCI ids or GPU UUIDs.

  `collect.py` does the copy, redacts, and refuses to write residue.
* Commit with `git commit -s`. No AI attribution lines.

## Placeholders

* `<W>`: the handoff checkout (below).
* `<WORK>`: holds `images/`, `src/`, `hf/`, `fixtures/` and `runs/`, on a file system every compute node sees.
  It needs about 260 GB for the fixtures and under 1 GB per stage, plus the image.
* `<RES>`: a checkout of the results branch, for `collect.py`.

## I0 and M0: image, Miles, tokenizer files, checkout

The image is the one the item 39 handoff imported (`docker://radixark/miles:kimi-k31`, amd64
`sha256:4a3295266f102ad956ce2c0462875c5566700b6172ca4cb2e3205e86ec29e1b7`). Link or copy it to
`<WORK>/images/miles-kimi-k31.sqsh`. Miles is the item 39 handoff's clone at `e48b55133a`; link it to
`<WORK>/src/miles-e48b551` or clone it again:

```bash
git clone --filter=blob:none https://github.com/radixark/miles.git <WORK>/src/miles-e48b551
git -C <WORK>/src/miles-e48b551 checkout -q --detach e48b55133a96758c4c3de47a21c4aa14882faa47
```

The fixtures take the release config and tokenizer of `moonshotai/Kimi-K3.1`, 11 small files (about 3 MB),
no weights. F0 checks their SHA-256 against `reference/b200-reference.json`:

```bash
huggingface-cli download moonshotai/Kimi-K3.1 --revision 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 \
  --local-dir <WORK>/hf config.json configuration_kimi_k3.py encoding_k3.py generation_config.json \
  kimi_k3_processor.py kimi_k3_vision_processing.py media_utils.py preprocessor_config.json tiktoken.model \
  tokenization_kimi.py tokenizer_config.json
```

The checkout:

```bash
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-54-multiupdate-20261208
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -2 --format='%H %s'
```

## Stages

```bash
SB="sbatch <site partition/account/cpu options>"
S=<W>/h100-handoff/k31-54-multiupdate-20261208/scripts/run_stage.sbatch
$SB --nodes=1 --gres=gpu:1 --time=01:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=f0,TAG=r1 $S
$SB --nodes=1 --gres=gpu:4 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=s1,TAG=r1 $S
$SB --nodes=1 --gres=gpu:4 --time=04:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=s3,TAG=r1 $S
$SB --nodes=1 --gres=gpu:4 --time=01:30:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=s2,TAG=r1 $S
$SB --nodes=2 --gres=gpu:4 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=s4,TAG=r1,IFNAME=<if> $S
$SB --nodes=2 --gres=gpu:4 --time=04:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=s3n2,TAG=r3,IFNAME=<if> $S
$SB --nodes=2 --gres=gpu:4 --time=04:00:00 --export=ALL,W=<W4>,WORK=<WORK>,STAGE=s3n2,TAG=r4,IFNAME=<if> $S
$SB --nodes=1 --gres=gpu:1 --time=01:00:00 --export=ALL,W=<W5>,WORK=<WORK>,STAGE=f0,TAG=r5 $S
$SB --nodes=2 --gres=gpu:4 --time=04:00:00 --export=ALL,W=<W5>,WORK=<WORK>,STAGE=s3n2,TAG=r5,IFNAME=<if> $S
```

F0 must finish before the others start; S1, S2 and S3 may run on different nodes at the same time.

**S3 rerun (r2).** Check this tip out into a new `<W2>`; do not move the `<W>` that S1, S2 or S4 run from.
Run `f0` from `<W2>` with a new `TAG`: it builds `_C` there and keeps the existing fixtures (it prints
"exists, kept"). Then run `s3` from `<W2>` with `TAG=r2`.

**S3 on two nodes (r3).** Same steps from a new `<W3>` at this tip: `f0` with a new `TAG` (fixtures kept),
then `s3n2` on two nodes with `TAG=r3` and `IFNAME`. Why: S3 on one node failed twice. In r1 (SGLang's base
host copy on) freeing that copy outlasted Miles' 120 s tick; in r2 (copy off) the release took 0.3 s, but the
first weight sync ran out of GPU memory in SGLang's LoRA stash (13 layers at rollout TP4: about 61 GB of
weights per GPU of 93 GB). S3N2 runs the same two cells with the B200 13-layer layout, so each GPU holds about
30 GB of weights, as on B200. The copy stays off (`S3_BASE_BACKUP`); SGLang keeps the launcher's memory
fraction (0.7). The cells are `n2-l13-strict-sc-u3` (gated) and `n2-l13-native-sc-u3` (reported).
**S3N2 rerun (r4).** Same steps from a new `<W4>` at this tip: `f0` with a new `TAG` (fixtures kept), then
`s3n2` on two nodes with `TAG=r4` and `IFNAME`. Why: in r3 every gate passed except the strict cell's
`readback_strict`. After the first weight update every SGLang ledger counter read 0 (strict and native, all
seams) and the forward count restarted from 1. The ledger's counters lived in SGLang's `weights` memory region;
with the base host copy off, SGLang restores only parameters (by the weight update) and registered buffers
after a resume, so the counters came back as zeros. The tip registers them as buffers. Expected in r4: every
rollout readback record after an update `complete` with nonzero strict counts, and `ledger.resets` 0.

**S3N2 on #1008's ledger (r5).** Same steps from a new `<W5>` at this tip: `f0` with `TAG=r5` (it rebuilds
`_C`, since `csrc/` changed; fixtures kept), then `s3n2` on two nodes with `TAG=r5` and `IFNAME`. Only S3N2
reruns. Why: row 54 is now stacked on #1008's last head `d651e280e`, whose ledger replaced r4's. #1008 ported
r4's fix onto its own ledger: one counts buffer plus slots and one (`rlk_ledger_counts`, `rlk_ledger_slots`,
`rlk_ledger_one`), and inside a forward a host tally added to the device counters once per forward. That
ledger has never been through a weights release and resume on a GPU; S3N2, with SGLang's base host copy off,
releases and resumes at every update. New gate for the strict cell, `ledger_through_updates`, on every
rollout rank: `ledger.resets` 0, the weight version moved past the first update, and the forward count and
every seam's strict count still grew after it, with 0 native calls. r4 passed the same cells on `4577efc9b`
(strict step-0 mean |d| 0.0331, native 0.0350).
Inside an existing allocation of the image you can run a stage by hand, once per node:

```bash
W=<W> WORK=<WORK> TAG=r1 bash <W>/h100-handoff/k31-54-multiupdate-20261208/scripts/stage.sh s1
```

Output goes to `<WORK>/runs/k31-54-<stage>-<TAG>/`:
* `stage-node<i>.log`: everything printed on node `i`;
* `identity-node<i>.json`: the preflight record;
* `<cell>/` and `<cell>.log`: one Miles run each, with `<cell>/row54/report.json` and `checker.json`;
* `<cell>.rc`: the cell's exit code and seconds; `<cell>.failfast` only when a scheduler died;
* `gates.json` and `summary.txt`: the verdict.

Each cell is `scripts/kimi_k31_multiupdate_run.py`, the same runner as on B200, with `--gpus-per-node 4` and
`--hardware H100`. The layout follows from 4 GPUs per node: trainer TP4 / EP4 and a rollout engine of TP4 on
each node. The 13-layer cells raise SGLang's static memory fraction to 0.85: its weights take about 61 GB per
GPU at TP4, and the launcher's fixture default (0.7) would leave too little of a 95 GB GPU for its pool.

The 13-layer cells also run with `--lora-base-cpu-backup off` (`S3_BASE_BACKUP`, default `off`). The
recipe default (on, as in every B200 run) has SGLang copy its frozen base, about 61 GB per GPU here, to
pinned host memory inside Miles' 120 s cell tick. In the first S3 attempt that copy outran the tick: the
engine paused anyway, Miles never resumed it, and the next rollout's prefill hit the paused pool
(`Pointer argument cannot be accessed from Triton`). With `off` the trainer keeps the base copy and
re-sends the base at every weight sync, outside the tick. The B200 13-layer runs (TP8, 30 GB per GPU)
finished that release in 15 s with the copy on. S3N2 keeps the copy off.

### Pass

`summary.txt` ends with `K31_54_<STAGE>_PASS`.

| Gate | Stage | Pass |
|---|---|---|
| F0.H | F0 | the 11 tokenizer/config files have the reference SHA-256 |
| F0.K | F0 | both fixtures have the release schema: the B200 tensor count and key-set digest |
| F0.C | F0 | `_C` is the checkout's build and has the #979 audit and base freeze guard |
| C.rc | S1-S4 | every cell rc=0 and wrote its report |
| C.U | S1, S3, S3N2, S4 | every update valid (10, or 3 on 13 layers): the rollout acknowledged the new adapter, the frozen base digest unchanged, LoRA elements changed |
| C.P | S1, S3, S3N2, S4 | every rollout on the trainer's just-streamed policy: version lag 0, adapter lag 0 |
| C.R | S1, S3, S3N2, S4 | every step's adapter digest identical on all SGLang ranks (4 per engine; 8 in S3N2 and S4) |
| C.K | S1, S3, S3N2, S4 | the #993 checker accepts the run |
| C.L | strict cells | trainer and rollout readback `complete` and `fallback_free` on every process that ran the model |
| C.O | strict cells | no outlier sample: no sample's mean logprob gap above 3x its step's median |
| C.S | S3, S3N2 | the cells used the recipe loss: score centering with `--rollout-top-logprobs-num 128` |
| C.T | S3N2 strict (r5 on) | on every rollout rank the SGLang ledger survived the updates: `resets` 0, the weight version moved past the first update, forwards and every seam's strict count grew after it, 0 native calls |
| N.C | S2 | the checker refuses both controls |
| N.L | S2 | lag found from the control sync on (steps 2-4) and kept out of the kernel totals; 1 valid update before it |
| N.V | S2 | skipped sync: version lag 1, 2, 3; stale adapter: version lag 0 and adapter lag 1 or more |

C.O catches a request whose decode diverges on its own, as one sample did after another request finished
early (the `kda_conv` pad-slot bug fixed in the pinned #1008 head). A whole-step mean hides that.

The 13-layer native cell in S3 and S3N2 (stock Miles and SGLang kernels) is reported, not gated. S3N2's
B200 reference is S3's (`reference/b200-reference.json`: 1 x 8 B200, the same TP8 layout).

**Reported, not gates:**
* per cell and step: the mean and max logprob gap, the share of tokens whose FP32 bits differ, the per-sample
  maximum;
* the step-0 gap (before any update, so it is pure kernel difference), strict against native;
* the fixture weight digests against B200 (seeded CUDA generators);
* per-cell seconds;
* the B200 numbers in `reference/b200-reference.json`, for the record only.

## Return

```bash
for st in f0 s1 s2 s3 s4; do
  python3 <W>/h100-handoff/k31-54-multiupdate-20261208/scripts/collect.py <WORK>/runs/k31-54-$st-r1 <RES>/results/k31-54-$st-r1
done
```

Collect the reruns the same way, under their own names (`k31-54-s3-r2`, `k31-54-s3n2-r3`, `k31-54-s3n2-r4`, `k31-54-f0-r5`, `k31-54-s3n2-r5`, ...).

`collect.py` copies, per stage, the summary, gates, identity and stage logs, and per cell: `launch.json`,
`row54/{report,checker,steps}.json`, the per-step token captures (gzipped, about 10 MB per cell), the last
readback record of every process, the trainer's sync records, and the cell log's last 300 lines. It copies no
weights, no Ray logs and no Triton cache. It turns paths into `<RUN>`, `<WORK>`, `<W>` or `<path>` and IPv4
addresses into `<ip>`, then scans for the run's host names, IPs, user, job id, PCI ids, GPU UUIDs and absolute
paths. On any hit it deletes its output and exits 2. Report that output instead of editing around it.

Push `<RES>` to `handoff/h100-k31-54-multiupdate-results-20261208`, including any failed or not-green runs.

## No B200 dry run

Skipped by Wenbo's call (2026-12-08: "取消在b200上的验证任务，直接交个h100做"). So `stage.sh` and
`run_stage.sbatch` have not run end to end before this handoff. What was checked instead:
* the runner, the observers and the evidence builder are the ones behind every B200 result (`--gpus-per-node`,
  `--hardware` and `--sglang-mem-fraction-static` are the only new runner flags);
* `check.py` on the B200 runs' outputs: it passes the controls' lag gates, and it fails the 13-layer policy-loss
  run on the pre-fix #1008 head on C.O (sample 46 at step 2), C.S (policy loss) and, for the 4-layer runs on the
  older #1008 heads, on C.L (the rollout readback was not `complete` there yet). That is what it should do;
* `collect.py` on a B200 13-layer run: 33 files, nothing private left.

Two things are therefore new on this hardware and only measured here:
* **13 layers at rollout TP4 on a 95 GB GPU (S3).** Its weights take about 61 GB per GPU in SGLang and about
  60 GB per GPU in the trainer (half of each, and the other side offloaded, at any time). Out of memory is a
  result: report it with the cell log, and do not retry on two nodes (a rollout engine there would still hold
  all 13 layers on 4 GPUs).
* **The 2-node layout (S4),** with one TP4 trainer group and one TP4 rollout engine per node.

If a stage fails for a reason outside the gates (Ray start, `IFNAME`, a path), report it as it is; the owner
fixes the script and sends a new tip.
