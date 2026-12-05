# H100 handoff: INK-56 batch-invariant attention kernel (1 x H100, 2026-12-04)

Part of the INK-56 strict worker (RFC #736, Inkling-2-Mini train/rollout logprobs bitwise equal).
This part covers only the new Triton attention kernel. It needs **one H100**, no second node and no
miles or SGLang launch.

## Round 2 (2026-12-05): SM90 backward launch config

Round 1 (handoff `659b4842f`) passed all five stages on H100 (results branch
`handoff/h100-ink56-strict-results-20261204`, `results/AK0` ... `AK4`, `AK-SUMMARY.md`). Its AK4
sweep found faster SM90 backward configs: dq (4 warps, 2 stages) instead of (8, 3), 29 % less
time over the four sweep cases, and dk/dv (4, 2) instead of (4, 1), 14 % less. This head sets
`LAUNCH_CONFIGS[9]` to forward (4, 2), dq (4, 2), dk/dv (4, 2) (code commit `0bbfbf9e8`). Only
SM90 changes: the SM100 entry, the kernel source and the forward are unchanged, so every B200
result stays as it was. The SM90 forward is unchanged too (same config).

Rerun **all five stages** on one H100, as in round 1 (same image, same scripts, `TAG=r2`), and
collect each stage as `<stage>-r2` (`collect.sh <RESULTS> AK1-r2 ...`, giving `results/AK1-r2/`)
so round 1 stays. What round 2 answers:
- AK1, AK3: the new backward config keeps every invariance and determinism check (48 tests,
  byte-identical digests);
- AK2: backward timings next to round 1's;
- AK4: the sweep now also compares the gradients of each dq / dk/dv candidate with the default's
  (`grad_bitwise_vs_default`, `grad_rel_l2_vs_default`). The rows for dq (8, 3) and dk/dv (4, 1)
  are the round 1 configs: they say whether the new default changed the SM90 gradient bits
  (reported, not gated; a change only means H100 gradient references from round 1 are replaced).

## Why

The strict worker runs one attention kernel on both sides: training (packed documents) and
rollout (prefill chunks and decode steps over a paged KV cache). The kernel must give the same bits
for a query row however it is called. On 8 x B200 it does (code below). This handoff checks the
same claims on SM90, where Triton compiles a different MMA path (wgmma instead of tcgen05):

1. **Three call modes are bitwise identical**: packed training, chunked prefill, paged decode
   (page 128, random page table, NaN in unwritten slots), the last two both unpacked and with
   the 3 query heads of a KV head packed into one tile (GQA-packed decode). Batch 1 / 8 / 32
   and packing position do not change any bit.
2. **The backward is deterministic** (no atomics): two runs, and alone vs packed, are bitwise equal.
3. **Semantics match Miles and SGLang**: window `pos_q - pos_k <= 1023`, bias below extent 1024,
   checked against Miles' flex attention (and SGLang FA4 when it runs on SM90).
4. **Run-to-run**: three fresh processes, one with an empty Triton cache, give byte-identical
   output digests.
5. **Fused sink / gate epilogue** (bf16 output for the O projection) is bitwise the strict
   formula, and the CUDA-graph capture of decode, prefill and training works (AK1 tests).
6. Single-layer timing on H100 (reported, no gate), and which launch config is fastest on SM90
   (AK4, reported, no gate; round 2 also reports whether the backward configs change gradient bits).

Code: this branch, implementation commits (files and git blob hashes in
`reference/code-blobs.txt`; AK0 checks them):
- `cc29fe593` kernel, forward + backward; `86b0f73e7` GQA-packed decode;
- `56ed971b7` faster forward (direct contiguous K/V addressing, paged K/V one page per tile,
  mask-free interior tiles on local layers); `fe68deea4` faster backward;
- `316d05340` CUDA-graph capture test; `40d1ed41c` reusable launch metadata (`meta=`);
  `478cfee19` d_rel zeroed inside the dq kernel; `40e70f11a` sink / gate epilogue with bf16
  output and a fused backward preprocess kernel; `cf04da1ec` TMA K/V loads for contiguous K/V
  on SM90 / SM100 and heaviest blocks first; `466948762` per-architecture launch configs (SM90
  starts from the SM100 values; AK4 measures the candidates);
- `ffc840b29` (code branch; the same files are committed here as `5ca8091b1`) optional fused
  relative projection: with `rel_r` / `rel_proj` the bias is computed in the kernel, bitwise
  equal to `project_relative_logits` (opt-in; it saves memory, not time);
- `ebbf10913` (code branch; here `0bbfbf9e8`) SM90 backward launch config from the
  round 1 H100 sweep (round 2 above).

Contiguous and paged K/V are two compilations of the same kernel source (the AK1 tests check
them bitwise); TMA is used only for contiguous K/V on compute capability >= 9, so the H100 run
is the first test of the TMA path on Hopper. Pure Triton: **no `_C` build** is needed (AK0
checks that `rl_engine._C` is not imported). No dependency on other sessions' commits.

## Resources and time

| Stage | What | Hardware | Expected | `--time` (upper bound) |
|---|---|---|---|---|
| AK0 | versions, GPU, code identity | 1 H100 | 5 min | 00:30:00 |
| AK1 | the kernel's 48 tests | 1 H100 | 10 min | 00:40:00 |
| AK2 | benchmark + semantic cross-checks vs flex / FA4 | 1 H100 | 15 min | 01:00:00 |
| AK3 | three-process digest | 1 H100 | 10 min | 00:40:00 |
| AK4 | launch-config candidates for SM90 (performance only) | 1 H100 | 15 min | 00:45:00 |

All five run in any order, each on one GPU: in its own single-GPU job (`run_1gpu.sbatch`) or,
when single-GPU slots are scarce, side by side on the GPUs of a 1 x 4 / 2 x 4 step
(`run_in_step.sh`, below). Each stage uses the one GPU torch sees after `CUDA_VISIBLE_DEVICES`
and checks only that GPU (found by UUID): it must be the only one visible to torch, have compute
capability 9.0 and hold at most 1 GiB at start, otherwise the stage stops with rc 96 / 95
(not a result: fix the pinning or wait for the GPU, rerun with a new `TAG`). AK2 / AK4 timings
are reported only; they are cleanest without other stages on the same node.
Not applicable here: NCCL settings (`NCCL_P2P_PXN_LEVEL=0` is for the two-node miles stages).

## Placeholders and environment

- `<WORK>`: working directory; holds `images/miles-inkling2-mini.sqsh` (the same image as the
  miles handoff `handoff/h100-miles-inkling2-20261126`, H0 digest
  `amd64 sha256:0a106222fae2ac646cbd8ca69b2d883dcd1da866b29d0b322e1bcbbbd8f789fa`; reuse the
  imported file, do not import again), `runs/`, `jobs/`. About 2 GB free is enough.
- `<REPO>`: a clean checkout of this handoff branch head (the code is in it).
- `<THIS_DIR>`: `<REPO>/h100-handoff/ink56-attn-kernel`.
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

**Software is the image's, unchanged: torch 2.14.1+cu130, Triton 3.8.0** (the same as the B200
runs). Do not `pip install` anything, inside or outside the image. The repo is used through
`PYTHONPATH=<REPO>` only. The container is started with enroot/pyxis (`srun --container-image`);
caches (Triton, inductor, HOME, TMPDIR) go to the run directory, so every run compiles the kernels
fresh for SM90.

```bash
SB="sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out"
mkdir -p <WORK>/jobs
X="--export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,REPO=<REPO>,TAG=r1"
```

`run_1gpu.sbatch` asks for `--gres=gpu:1 --cpus-per-task=8 --mem=64G`; change only the resource
lines if your cluster names GPUs differently, and report it. Each run writes
`<WORK>/runs/ink56-attn/<stage script>-<TAG>/` and refuses to start (rc 97) if that directory
exists: **every rerun needs a new `TAG`**.

### Running the stages inside a 1 x 4 or 2 x 4 step (no `--overlap`)

Inside a running miles-image step that owns the node's GPUs (pyxis sets
`NVIDIA_VISIBLE_DEVICES=all`; that is fine), start each stage with `run_in_step.sh`, pinned to
one GPU with `CUDA_VISIBLE_DEVICES=<k>`; different `k` run in parallel. The step must mount
`<WORK>`, `<REPO>` and `<THIS_DIR>`. Example, four stages at once and then AK4:

```bash
cd <REPO>
E="WORK=<WORK> THIS=<THIS_DIR> REPO=<REPO>"
env $E TAG=r1 CUDA_VISIBLE_DEVICES=0 bash <THIS_DIR>/scripts/run_in_step.sh <THIS_DIR>/scripts/ak0_env.sh &
env $E TAG=r1 CUDA_VISIBLE_DEVICES=1 bash <THIS_DIR>/scripts/run_in_step.sh <THIS_DIR>/scripts/ak1_tests.sh &
env $E TAG=r1 CUDA_VISIBLE_DEVICES=2 bash <THIS_DIR>/scripts/run_in_step.sh <THIS_DIR>/scripts/ak2_bench.sh &
env $E TAG=r1 CUDA_VISIBLE_DEVICES=3 bash <THIS_DIR>/scripts/run_in_step.sh <THIS_DIR>/scripts/ak3_repeat.sh &
wait
env $E TAG=r1 CUDA_VISIBLE_DEVICES=0 bash <THIS_DIR>/scripts/run_in_step.sh <THIS_DIR>/scripts/ak4_config_sweep.sh
```

Each line prints `<stage> on CUDA_VISIBLE_DEVICES=<k>: rc=<rc>`. The stage output is in
`<run dir>/stage.log` (give it to `collect.sh` as the job log). Do not pin two stages to the same
GPU, and leave GPUs that other work is using out (the idle check stops the stage on a busy GPU).
`run_in_step.sh` records the code identity (`git.txt`) inside the step with
`git -c safe.directory=*`.

## AK0. Environment and code identity

```bash
$SB $X --time=00:30:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/ak0_env.sh
```

Gates (`verdict.json`, printed as `PASS` / `FAIL` lines, last line `AK0 PASS`):
- torch `2.14.1+cu130`, Triton `3.8.0`, compute capability `9.0`;
- the four kernel files have the blob hashes in `reference/code-blobs.txt`;
- `git status --porcelain -uno` of `<REPO>` is empty (`git.txt`);
- `rl_engine._C` is not imported.

Also recorded, not gated: GPU name and memory, driver, whether SGLang FA4 imports (`env.json`).

## AK1. Tests

```bash
$SB $X --time=00:40:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/ak1_tests.sh
```

Gate: `pytest.log` ends with **`48 passed`**, nothing failed, skipped or errored (B200, current code:
48 passed in the miles image and in the RL-Kernel env). The bitwise tests use `torch.equal` (exact); the
accuracy tests use the B200 tolerances unchanged (forward vs fp32 dense reference: LSE atol 2e-3,
out atol 1.5e-2; gradients relative L2 < 1e-2). One test also asserts that contiguous calls share one compiled
kernel and paged calls add at most one more. New since the 24-test version: CUDA-graph capture
and replay (decode packed / unpacked, chunk, training forward + backward), reused `meta=`,
d_rel fully written with a NaN-poisoned allocation (5 layouts), the gated epilogue equal to
the strict formula bitwise (local / full x fp32 / bf16 context, all modes) and the gated
backward deterministic and close to an fp32 reference (5 layouts). New since the 40-test
version: the fused relative projection bitwise equal to the projected `rel` (local, full,
window 100; ungated and gated; training and paged decode) and its backward (d_q, d_k, d_v,
d_r, d_proj) deterministic and close to an fp32 reference (5 layouts).

## AK2. Benchmark and semantic cross-checks

```bash
$SB $X --time=01:00:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/ak2_bench.sh
```

Gates (B200 values in brackets, from `reference/b200-cc29fe593/b200-AK2-bench.json`; the
current code gives the same values to the digits shown, RL-Kernel env, B200):

| Gate | Rule |
|---|---|
| window 1023, LSE vs flex (bias +8 at distance 1023) | max abs <= 1e-4 [1.9e-6] |
| window 1022 / 1024, LSE vs flex | >= 0.1 [2.12] / >= 2e-4 [9.5e-4]: the boundary is where Miles puts it |
| full layer, extent cut-off, LSE vs flex | <= 1e-4 [1.9e-6] |
| window 1023, LSE vs FA4 (only if FA4 ran) | <= 1e-3 [6.7e-6] |
| each training shape: LSE vs flex | max abs <= 1e-4 [3.8e-6] |
| each training shape: out vs flex | rel L2 <= 5e-3 [1.7e-3] (flex output is bf16) |
| each training shape: grads vs flex | max rel L2 <= 1e-2 [3.4e-3] |
| decode B32 x 6144, local and full, packed and unpacked | **bitwise** equal to the training call |

FA4 (SGLang `flash_attention_v4`) is a comparator only. If it does not import or errors on SM90,
`bench.json` has `fa4_error`; that is recorded, not a failure. Timings (ms, single layer, Hq 24 /
Hkv 8 / D 128, sequences up to 6144) are reported next to B200's, no gate.

## AK3. Three-process digest

```bash
$SB $X --time=00:40:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/ak3_repeat.sh
```

`digest.py` runs a fixed workload (inputs from a CPU generator: same bytes everywhere) in the three
modes plus the backward, and writes the sha256 of every output. It runs three times in fresh
processes, the third with an empty Triton cache. Gates: the three `digest_*.json` files are
**byte-identical**; inside each, chunk == training and decode (unpacked and GQA-packed) ==
training (**bitwise**) for local and full layers. The H100 digests are not expected to equal
B200's (different MMA hardware); the B200 digest is for information only.

## AK4. Launch-config candidates (performance only)

```bash
$SB $X --time=00:45:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/ak4_config_sweep.sh
```

`config_sweep.py` sets `LAUNCH_CONFIGS[9]` in-process to each candidate (forward (4,2) (8,2)
(4,3) (8,1) and BLOCK_M 128 with 8 warps; dq (8,3) (8,2) (4,2) (4,1); dk/dv (4,1) (8,1) (4,2)
(8,2), as (num_warps, num_stages)) and records the minimum kernel time per call for local / full
layers at 6144 and 13k packed tokens (`config_sweep.json`). Each forward candidate's output and
each dq / dk/dv candidate's four input gradients (d_q, d_k, d_v, d_rel) are compared with the
default config's: `max_abs_vs_default` / `bitwise_vs_default` (forward) and
`grad_rel_l2_vs_default` / `grad_bitwise_vs_default` (backward). Gates: at least one candidate
ran, every forward candidate is within 2e-2 (max abs) of the default and every backward
candidate within 1e-2 (relative L2 of each gradient); bits are reported, not gated (configs may
change bits; within one config all modes are bitwise equal). A candidate that fails to compile
is recorded with its error, not a failure. B200 sweep:
`reference/b200-current-miles-image/b200-AK4-config-sweep.json` (the SM100 defaults won there);
H100 round 1 chose the SM90 entry now in `LAUNCH_CONFIGS`.

## Failures

- Never change a script, a threshold, the code or the image to make a gate pass.
- A stage that fails (any `FAIL` line, a traceback, a compile error, a timeout) is kept as it is:
  collect it with `NOT_GREEN=1` (below) into `not-green-attempts/<stage>-<run dir>/`, then rerun
  once with a new `TAG`. If it fails again, stop and report both attempts.
- rc 95 (not compute capability 9.0), 96 (pinned GPU busy, or torch sees not exactly one GPU after
  `CUDA_VISIBLE_DEVICES`) and 97 (run directory
  exists) are setup problems, not results: fix the allocation or the `TAG` and rerun.
- A Triton compile error on SM90 is a result: report the first traceback with file and line.

## What was checked on B200

Current code (`5ca8091b1` / `ffc840b29`), the scripts here launched with the commands above (`EXPECT_CC=10.0`,
one B200 each) in the miles image (Triton 3.8): see `reference/b200-current-miles-image/`
(filled from the dry run of this handoff head). Before that, during development on the same
code: 48 passed in the miles image and in the RL-Kernel env (Triton 3.7).

Pinned-GPU launch (`run_in_step.sh`), one miles-image step on a 2-GPU B200 allocation where Slurm
set `CUDA_VISIBLE_DEVICES=0,1` and pyxis `NVIDIA_VISIBLE_DEVICES=all`: AK0, AK1, AK3 on
`CUDA_VISIBLE_DEVICES=1` while AK2, AK4 ran on `CUDA_VISIBLE_DEVICES=0` at the same time, all
`PASS` (48 passed); `collect.sh` with `stage.log` as the job log: scan clean.  Negative checks:
`CUDA_VISIBLE_DEVICES=0,1` (two GPUs) stops with rc 96; with a 3 GiB process on GPU 1, AK0 pinned
to GPU 1 stops with rc 96 ("GPU busy") while AK0 pinned to GPU 0 passes.

Earlier code, same scripts in the miles image, all `PASS`: `fe68deea4` (24 tests, no reference
copy), `56ed971b7` (`reference/b200-6551eb3f2-miles-image/`), `cc29fe593` (17 tests,
`reference/b200-cc29fe593/`; there AK2 and AK3 ran a revision of `common.sh` without
`host.txt`). `collect.sh` on those runs: scan clean; on an AK1 run without `host.txt` it stops
with rc 1 on the GPU node's name in `junit.xml`, as intended.

Round 2 head (`0763721e5`, SM90 backward configs; B200 code unchanged), one B200 in the miles image
via `run_in_step.sh`: AK0, AK1 (48 passed), AK4 `PASS`; in the AK4 sweep every dq and dk/dv
candidate gives gradients bitwise equal to the SM100 default (so on B200, Triton 3.8 and 3.7,
num_warps / num_stages do not change the backward bits). `reference/b200-current-miles-image/`
now holds this run's AK0 environment, AK4 sweep and AK0 / AK1 / AK4 verdicts (AK2 / AK3 from the
previous head: the B200 code is the same).

H100 round 1 (`659b4842f`): all five stages `PASS` (48 passed; decode, chunk and training bitwise;
digests byte-identical; semantics vs flex / FA4 as on B200; timings about 2x B200's).

## What to send back

Push the fork branch `handoff/h100-ink56-strict-results-<date>` (the coordinator names the date)
with, per stage, `results/<stage>/` (`AK0` ... `AK4`):

```bash
WORK=<WORK> THIS=<THIS_DIR> REPO=<REPO> <THIS_DIR>/scripts/collect.sh <RESULTS> AK1 \
    <WORK>/runs/ink56-attn/ak1_tests-r1 <WORK>/jobs/exp-<job>.out
```

(For stages started with `run_in_step.sh` the job log is `<run dir>/stage.log`.)

`collect.sh` copies `git.txt`, `gpu.txt`, `env.json`, `pytest.log`, `junit.xml`, `bench.json`,
`bench.log`, `digest_*.json`, `digest_*.log`, `config_sweep.json`, `config_sweep.log`,
`verdict.json` and the job log (as `job.log`),
replaces `<WORK>`, `<REPO>`, `<THIS_DIR>`, the host name (`node-a`) and the user name, then scans
for paths, e-mail, IP addresses, PCI bus ids, UID/GID and job ids and exits 1 if any is left.
Remove such hits by hand (hosts become `node-a` / `node-b`) and rerun the scan before committing.
All collected files are text; nothing binary is sent. Also add `AK-SUMMARY.md` (round 2:
a section added to it): each stage's verdict,
the AK2 timing table next to B200's, the AK4 table (fastest config per kernel and layer type),
the GPU (80 or 94 GB) and driver, and every deviation
(resource lines, reruns and why). `git add -f` the `*.log` files. Commit with `git commit -s`, no AI
attribution lines. Push only the results branch: no PR, no comment.

Do not send the run directories' caches (`triton-cache*`, `inductor-cache`, `home`, `tmp`).
