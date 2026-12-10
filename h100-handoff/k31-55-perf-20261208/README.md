# H100 handoff: Kimi-K3.1 native Miles vs Miles + RL-Kernel strict, performance and memory (RFC #924 row 55), 1 x 4 and 2 x 4 H100, round 2 (#1008 `ae3fc5730`)

## Why

RFC RL-Align/RL-Kernel#924 row 55 (`perf_memory_report`) compares native Miles with Miles + RL-Kernel strict:
* the trainer binding is item 39 (#1003);
* the SGLang rollout binding is item 40 (#1008).

Every cell runs both arms in **one job on the same node(s)**: native first, then strict. Each arm gets its own cold,
node-local compile caches. Each cell is then checked by Flink's tools, unchanged:
* #992 `kimi_k31_comparison` (the comparison check, or conditions-only for the substituted loss);
* #994 `kimi_k31_perf_report` (performance report and chart);
* #995 `kimi_k31_evidence_bundle` (create, which refuses without a row 54 report; then create-probe + verify).

On B200 (8 GPUs per node) all of this ran at 4 and 13 layers, on 1 and 2 nodes, for both losses, on earlier item 40
heads; on this code only a 4-GPU dry run ran (last section). This handoff
repeats it on **Hopper (SM90) nodes with 4 GPUs**.

**H100 numbers are compared with H100 numbers only.** `reference/b200-cells.json` holds the B200 medians and
ratios for reading, never as a gate.

## Round 2: what changed since round 1

Round 1 (branch `handoff/h100-k31-55-perf-20261208`, results `handoff/h100-k31-55-perf-results-20261208`) ran
C1-C4 on #1008 head `4577efc9b`. All 4 cells passed. Its medians are in `reference/h100-r1-cells.json`, for reading
only.

This round reruns the same cells on #1008 head `ae3fc5730`. The only code change on the rollout path is `84b313ca8`
(fewer seam kernels per decode step: the readback ledger tally and the KDA conv state copy). The cells, sizes,
steps, gates and scripts are the same as round 1. The only differences are the code under test, `TAG=r2` and the
branch names.

P0 is unchanged: if round 1's `<WORK>` still holds the image digest, tokenizer, dataset and the 4L fixture,
skip P0 and reuse them (`preflight.py` checks the fixture keyset).

## What fits on 4-GPU nodes

The B200 cells use TP8 = EP8 inside one node. The run here pins:
* trainer TP4 inside a node;
* EP = all GPUs of the cell (EP4 on 1 node, EP8 on 2 nodes);
* rollout TP4.

Without these overrides, Miles would stretch TP8 across both nodes.

| Layers | 1 x 4 (EP4) | 2 x 4 (EP8) |
|---|---|---|
| 4 | yes (B200 dry run at EP4 on 4 GPUs: peak 59.3 GiB per rank) | yes |
| 13 | **no**: twice the experts per rank of the B200 EP8 run, about 96 GiB or more, over the 95 GiB of an H100 | optional; B200 peak 69 GiB per rank at EP8, so about 75 GiB expected |

Out of memory in an optional cell is a result: report it.

## Stages

| Stage | What | GPUs | Time (B200) | Limit to ask | Gate |
|---|---|---|---|---|---|
| **I0** | Miles Kimi-K3.1 image: reuse the import from item 39's / item 40's handoff | none | done | 3 h if missing | `preflight.py` identity |
| **M0** | Miles at `e48b551` + this checkout | none | 2 min | 15 min | `git log` below |
| **P0** | tokenizer, dataset, 4L + 13L fixtures (needs Hugging Face access) | 1 | see note | 3 h | `P0_DONE` |
| **C1** | `l4-n1-policy`: 4L, 1 node, `policy_loss` | 1 x 4 | 45 min | 3 h | `K31_55_CELL_PASS` |
| **C2** | `l4-n1-sc`: 4L, 1 node, `score_centering` (recipe) | 1 x 4 | 50 min | 3 h | `K31_55_CELL_PASS` |
| **C3** | `l4-n2-policy`: 4L, 2 nodes | 2 x 4 | 40 min | 3 h | `K31_55_CELL_PASS` |
| **C4** | `l4-n2-sc`: 4L, 2 nodes | 2 x 4 | 40 min | 3 h | `K31_55_CELL_PASS` |
| **C5** (optional) | `l13-n2-policy`: 13L, 2 nodes | 2 x 4 | 65 min | 5 h | `K31_55_CELL_PASS` or OOM reported |
| **C6** (optional) | `l13-n2-sc`: 13L, 2 nodes | 2 x 4 | 65 min | 5 h | `K31_55_CELL_PASS` or OOM reported |

Order:
1. I0, M0, P0.
2. C1 and C2 at the same time, one per node.
3. C3, then C4.
4. C5 and C6 if time is left.

Every cell needs **all GPUs of its node(s) idle and exclusive**: it is a performance measurement.
* A cotenant would change the numbers.
* Miles' Ray takes the fixed ports 6379 and 8265.

The 13-layer fixture (210 GB) is only needed for C5/C6. Generate it in P0 only if C5/C6 will run (`LAYERS="4 13"`,
the default).

## Tree

`<W>` is this branch's tip. The code under test is `bdf36a1e5`: the row 55 branch (draft PR #1063, `81bbc907b`)
with draft PR #1008's head `ae3fc5730` merged. #1008 carries strict top-128, the KDA conv pad-slot fix, the logp
host-sync fix and the seam kernel cut; item 39 (#1003) is inside it. The commit after `bdf36a1e5` adds only this
folder and two files that come unchanged from row 54's branch, so that P0 can build the same fixtures:
* `rl_engine/validation/kimi_k31/hf_fixture.py`;
* `rl_engine/validation/kimi_k31/data/k31_tensor_template.json`.

`preflight.py` stops the cell (exit 3) in these cases:
* `<W>` has tracked changes;
* image identity differs (torch, CUDA, Triton, SGLang, image Miles, Megatron);
* the Miles checkout or the fixture keyset differs;
* the GPU count or the capability is not 4 x SM90.

## Rules

* **Use a new, self-contained checkout.** Create `<W>` with `git init` + fetch, not `git worktree`: the container
  does not mount a parent repository.
  * Change no file.
  * The build writes `build/`, `rl_engine/_C*.so` and the run's copy under `<WORK>/runs`. These are untracked;
    that is expected.
* **Install nothing.** Everything runs inside the imported image.
* **GPUs idle at start.** Every visible GPU must hold less than 1 GiB. Otherwise the cell exits 96. That is not
  a result: rerun with a new `TAG`.
* **Report failures as they are.** Change no script, bound or size. Keep a failed run's directory unchanged and
  rerun only with a new `TAG`.
* **Two nodes:** pass the inter-node interface as `IFNAME`. Only 2-node cells set these variables:
  * `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to `IFNAME`;
  * `NCCL_RUNTIME_CONNECT=0`;
  * an external Ray cluster across both nodes.

  1-node cells set none of them.
* **Push only** the results branch `handoff/h100-k31-55-perf-r2-results-20261209`. No PR, no comment.
* **Redaction.** Nothing pushed may contain:
  * host names, their DNS domain or node numbers;
  * interface addresses and network-device names (the `IFNAME` value, `NCCL_IB_HCA` devices);
  * job ids or user names;
  * absolute paths;
  * PCI ids or GPU UUIDs.

  `collect.py` copies and redacts. It re-creates the #995 probe on the redacted bytes, verifies it, and refuses
  (removing its copy) if anything is left.
* Commit with `git commit -s`. No AI attribution lines.

## Placeholders

* `<W>`: the handoff checkout.
* `<WORK>`: a file system every compute node sees, holding:
  * `images/`, `src/`, `data/`, `fixtures/` (4L 59 GB, 13L 211 GB);
  * `runs/` (about 3 GB per cell).
* `<RES>`: a checkout of the results branch.
* `<IF>`: the inter-node network interface (2-node cells).

## I0: image

Reuse item 39's / item 40's import:

```bash
ln -s <existing>/miles-kimi-k31.sqsh <WORK>/images/miles-kimi-k31.sqsh
```

If it is missing, import it (about 50 min):

```bash
enroot import -o <WORK>/images/miles-kimi-k31.sqsh docker://radixark/miles:kimi-k31
```

P0 writes `<WORK>/images/miles-kimi-k31.sqsh.sha256`. The run manifests record it as the image digest.

| Component | Expected (`reference/expected_identity.json`) |
|---|---|
| torch | 2.14.1+cu130, CUDA 13.0 |
| Triton | 3.8.0 |
| SGLang | `35708f76dfb7` |
| image Miles | `921999cc037a` |
| Megatron-LM | `eb547f33e` |

## M0: Miles source and checkout

```bash
git clone --filter=blob:none https://github.com/radixark/miles.git <WORK>/src/miles-e48b551
git -C <WORK>/src/miles-e48b551 checkout -q --detach e48b55133a96758c4c3de47a21c4aa14882faa47
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-55-perf-r2-20261209
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -2 --format='%H %s'
```

## P0: inputs (1 GPU, Hugging Face access)

```bash
sbatch <site options> --gres=gpu:1 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,LAYERS="4 13" \
  <W>/h100-handoff/k31-55-perf-20261208/scripts/run_prep.sbatch
```

P0 does the following:
* it hashes the image;
* it downloads the tokenizer files of `moonshotai/Kimi-K3.1-Pro` at revision `80aff651e9b2` and checks them
  against `expected_identity.json`;
* it downloads `zhuzilin/dapo-math-17k`;
* it generates the fixtures with row 54's generator: the release config cut to 4 / 13 layers, deterministic
  weights.

The log ends with `P0_DONE`. A fixture's keyset must equal the B200 keyset. Its weight hash is recorded, not gated,
because the weights are generated on the local GPU. If the node has no Hugging Face access, put the tokenizer files
in `<WORK>/hf-k31-tokenizer/` and the dataset in `<WORK>/data/dapo-math-17k/` by hand; P0 then checks the hashes and
skips the download.

## C1-C6: cells

```bash
S=<W>/h100-handoff/k31-55-perf-20261208/scripts/run_cell.sbatch
SB="sbatch <site partition/account options> --exclusive"
# C1, C2 (one node each, may run at the same time)
$SB --nodes=1 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,TAG=r2,CELL=l4-n1-policy,LAYERS=4,NODES=1,LOSS=policy $S
$SB --nodes=1 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,TAG=r2,CELL=l4-n1-sc,LAYERS=4,NODES=1,LOSS=recipe $S
# C3, C4 (two nodes)
$SB --nodes=2 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,TAG=r2,CELL=l4-n2-policy,LAYERS=4,NODES=2,LOSS=policy,IFNAME=<IF> $S
$SB --nodes=2 --time=03:00:00 --export=ALL,W=<W>,WORK=<WORK>,TAG=r2,CELL=l4-n2-sc,LAYERS=4,NODES=2,LOSS=recipe,IFNAME=<IF> $S
# C5, C6 (optional)
$SB --nodes=2 --time=05:00:00 --export=ALL,W=<W>,WORK=<WORK>,TAG=r2,CELL=l13-n2-policy,LAYERS=13,NODES=2,LOSS=policy,IFNAME=<IF> $S
$SB --nodes=2 --time=05:00:00 --export=ALL,W=<W>,WORK=<WORK>,TAG=r2,CELL=l13-n2-sc,LAYERS=13,NODES=2,LOSS=recipe,IFNAME=<IF> $S
```

Each arm runs 6 rollout+train steps with these settings:
* rollout batch 8 x 8 samples, responses up to 3072 tokens, seed 1234;
* `--loss policy` (`policy_loss`) or `--loss recipe` (`score_centering`, the recipe's loss).

Output goes to `<WORK>/runs/k31-55-<CELL>-<TAG>/`:
* `native/`, `strict/`: per-arm logs, step probes, memory samples, and the strict readback ledger;
* `post/`: #992 / #994 / #995 outputs and their exit codes;
* `cell/`: the evidence folder in the B200 layout;
* `gates.json`, `summary.txt`.

### Pass

`summary.txt` ends with `K31_55_CELL_PASS` when every gate holds:

| Gate | `policy` cell | `recipe` (`sc`) cell |
|---|---|---|
| G1 | both arms exit 0 with 6 step rows | same |
| G2 | `_C` built here for SM90 (capability 9.0, loaded from the run's copy) | same |
| G3 #992 | conditions-only (exit 2: the loss is substituted), strict provenance accepted | comparison check, exit 0 |
| G4 #994 | not applicable (it reads comparison checks only) | report exit 0, `performance.json` written |
| G5 #995 | create-probe + verify exit 0 | same |

#995 `create` is expected to refuse: there is no row 54 report for these runs. The refusal is kept in
`cell/bundle-create-refusal.txt`.

These are reported, not gated (`gates.json` `report`):
* strict / native median step, rollout and train time (steps 1-5);
* peak HBM per rank and the strict - native difference;
* decode throughput at 16 running requests, with the CUDA-graph flag.

## Collect

For every finished cell, pass or fail:

```bash
python3 <W>/h100-handoff/k31-55-perf-20261208/scripts/collect.py --run <WORK>/runs/k31-55-<CELL>-<TAG> \
  --w <W> --work <WORK> --res <RES> --ifname <IF>
```

`--ifname` takes the `IFNAME` the 2-node cells ran with; pass it for every cell. Device names set in
`NCCL_*`/`GLOO_*` interface or HCA settings, and DNS domains printed after a host name, are also found in the logs
themselves; both become placeholders (`<IFACE>`, no domain) and are checked for afterwards.
Every private IPv4 address becomes `<ip>`, also inside URL-encoded URLs (`http%3A%2F%2F<ip>%3A20000`); any private
address left over, `10.0.0.x` included, is residue. Earlier versions wrote `10.0.0.N` placeholders instead.

A results folder collected before this was added may still hold the domain or the interface name: remove it
and collect again with this version. Run it on the machine that ran the cell, as the same user. It reads the run's `.secrets-r*` files; they are never
copied. It writes `<RES>/k31-55/<CELL>-<TAG>/` and prints `probe_verified`. It exits 1 and writes nothing if
residue is left: report that instead of editing the copy. Then:

```bash
git -C <RES> add k31-55 && git -C <RES> commit -s -m "k31-55 H100 cells, round 2" && git -C <RES> push origin HEAD:handoff/h100-k31-55-perf-r2-results-20261209
```

Report back:
* the results branch SHA;
* each cell's last `summary.txt` line;
* the stages that did not run.

## B200 dry run of these scripts

Before round 1, the cell scripts ran on B200 (`EXPECT_CC=10.0`, 4 of a node's 8 GPUs) from a self-contained
checkout of round 1's branch (`ae0d32bd2`, code `f0faf43f1`): cell `l4-n1-policy`, `STEPS=3`, TP4 / EP4 / rollout TP4.
* It ended with `K31_55_CELL_PASS` (G1, G2, G3, G5 true; G4 not applicable).
* Strict / native medians over steps 1-2: step 1.11, rollout 1.33, train 0.99. Peak HBM per rank: 59.3 GiB native,
  50.8 GiB strict.
* Decode at 16 running requests: native 5,899 tok/s, strict 4,371 tok/s, both with CUDA graphs.
* `collect.py` on that run: probe verified, no residue.

`EXPECT_CC` exists only for that dry run; leave it unset on H100.

Round 2 repeated the dry run from a self-contained checkout of this branch (`b80ceb4f7`, code `bdf36a1e5`), same
cell and settings:
* It ended with `K31_55_CELL_PASS` (G1, G2, G3, G5 true; G4 not applicable).
* Strict / native medians over steps 1-2: step 0.96, rollout 1.33, train 0.83. Peak HBM per rank: 59.2 GiB native,
  51.1 GiB strict.
* Decode at 16 running requests: native 6,081 tok/s, strict 4,545 tok/s, both with CUDA graphs.
* `collect.py` on that run: probe verified, no residue.

Two measured steps on 4 of 8 GPUs check that the scripts run; they are not a result.

**No B200 rerun of the full cell matrix on this code.** The 8-cell B200 rerun on round 1's code (`f0faf43f1`)
was cancelled by Wenbo's call ("取消在b200上的验证任务，直接交个h100做", 2026-12-08): round 1's code went to H100 directly, and so does this round's.
`reference/b200-cells.json` therefore holds B200 numbers from earlier item 40 heads only (`8be4935ac`, `64f10a981`).
