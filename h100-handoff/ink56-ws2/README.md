# H100 handoff: INK-56 WS2 (deterministic EP / FSDP2 gradients, checked weight sync, SGLang TP readback)

## Why

RFC #736 WS2 rows, beyond the strict train/rollout logprob gate (which does not depend on them):

| Row | What this handoff proves on 2 x 4 H100 |
|---|---|
| INK-35 | Miles TorchTitan FSDP2 + EP training reduces gradients in a fixed order: EP token-expansion backward folds the 8 slot gradients per token in FP32, slot order; every FSDP2 reduce-scatter is a fixed balanced tree over an `all_to_all` (works across nodes; on one host it equals the CUDA-IPC `DeterministicCollective` bit for bit) |
| INK-21 | the core layers (L6-17, 3 visits per forward) get their three visit gradients folded in FP32 in a fixed visit order (default 2, 1, 0 as one running FP32 sum; 0, 1, 2 with `WS2_VISIT_ORDER=forward`) and reduce-scattered as FP32, instead of autograd summing them in BF16 before FSDP2's single reduce-scatter |
| INK-41 / 58 / 60 | after **every** Miles weight update, each trainer rank rebuilds the exact tensors its colocated SGLang engine must hold (TorchTitan -> HF -> SGLang name table, `qkvr` packing, TP shards), digests them with SGLang's own GPU checksum, reads the engine's per-parameter GPU checksums back, compares, flushes the engine cache and only then publishes the version |
| INK-36 | SGLang TP2 / TP4 readback: every TP rank's parameters equal the shard layout rebuilt from the checkpoint; feeds `topology_contracts.qualify_tp_ep` |

The code is in `rl_engine/distributed/algorithms/inkling2_ep.py`, `inkling2_fsdp.py`, `tensor_digest.py`,
`rl_engine/integrations/common/inkling2_weight_sync.py`, `inkling2_ws2.py`, `inkling2_sglang_readback.py`. Everything is
switched on through `RL_KERNEL_INKLING2_*` variables only (`scripts/ws2_env.sh`); `scripts/run_inkling2_mini.py` and its
arguments are the same in every arm.

**What is not claimed**: native Miles keeps its own non-deterministic kernels (flex-attention backward), which these
hooks do not replace, so native-arm reproducibility is measured, not gated. R3 routing replay is not used (routes come
from the strict model). Speed of the strict arm is not a performance result (reference attention).

## Code under test

Branch `handoff/h100-ink56-ws2-20261204` = the WS2 code branch `feat/ink56-ws2` (on `cab48e08a`) plus two merges,
exactly the code the B200 runs used:

| part | commit |
|---|---|
| WS2 (merged as #1061 into `test-Inkling`) | `66993960b` |
| Miles TorchTitan strict binding, ARITH v1/v2/v3 (#1048 head) | `e9fc80574` |
| strict Inkling 2 Mini model, arithmetic v1/v2/v3 (merged as #1029 into `test-Inkling`) | `3c72c0a04` |

Toolchain: the Miles image only (torch 2.14.1+cu130, Triton 3.8.0, SGLang 99f0be56, Miles 1e1d3fe8). Strict bitwise
results depend on the Triton version, so nothing here runs outside the image. This branch is the merged WS2 stack plus the #1048 binding;
W0 records the checkout's HEAD and tree.

## Arithmetic contract

This round runs the strict arms under `RL_KERNEL_INKLING2_ARITH=v2` and `=v3` (v2: tensor-core GEMM and Triton
attention; v3: v2 plus the fused lm_head; the strict-env module in the binding documents them). The v1 results
(`results/ink56-ws2-W1`, `-W1-r2`, W2, W3) are already in the PR and are not rerun. Pass `WS2_ARITH=v2` or `v3` in
`--export` (recorded in each run's `launch_env.txt`); both arms of a comparison share it, and the kernel ids the run
records must name the same arithmetic. v3 on B200 depends on the ptxas that assembles the kernels: record it as the
strict-model runbook says; H100 is unaffected.

### v2/v3 round: stages and order

| stage | v2 | v3 | nodes | ask |
|---|---|---|---|---|
| W0 preflight, once | `TAG=r2` | not needed | 1 x 4 | 1 h |
| W1 reproducibility, hooks off vs on | `TAG=v2a` and `TAG=v2b` | `TAG=v3a` and `TAG=v3b` | 2 x 4 | 4 h each |
| W2 weight sync after every update | `TAG=v2` | `TAG=v3` | 2 x 4 | 3 h each |

W3 (SGLang TP readback) does not depend on the arithmetic and is not repeated. Order: W0, W1 v2 a, W1 v2 b, W2 v2,
then the same for v3. Pass criteria are the ones under W1 and W2 below; for W1 the pair `a`/`b` must be bitwise equal
and the hooks-on arm must match hooks-off, exactly as for v1. Results go in `results/ink56-ws2-W1-v2`,
`-W1-v3`, `-W2-v2`, `-W2-v3`. A failure is a result: keep the run unchanged under `not-green-attempts/` and rerun only
with a new `TAG`.

## Placeholders and prerequisites

- `<WORK>`: the work directory of the native Miles H100 handoff, shared by both nodes; its H0/H1 must have passed
  (`<WORK>/images/miles-inkling2-mini.sqsh`, `<WORK>/models/Inkling-2-Mini-bf16`, `<WORK>/datasets/dapo-math-17k`).
  Outputs go to `<WORK>/ink56-ws2/runs/`. Nothing is downloaded or installed.
- `<RLK>`: a clean checkout of the combined INK-56 handoff branch (binding, strict model, this folder, and
  `h100-handoff/ink56-miles-binding/reference/b200-rollout0.pt`). Do not edit it while a stage runs.
  This branch carries the file (11,455,497 bytes, sha256 `fcc7356b809b16261c58fcaaf16855549f8611f7bef821ed07a6984787415eff`);
  check the hash before W1. `w1_repro.sh` also accepts `REF_ROLLOUT=<file>` to point at another copy of the same bytes.
- `<THIS_DIR>` = `<RLK>/h100-handoff/ink56-ws2`. `<PART>`, `<ACCOUNT>`: your Slurm partition / account; job names `exp`.

```bash
SB="sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/ink56-ws2/jobs/exp-%j.out"
mkdir -p <WORK>/ink56-ws2/jobs
```

`rl_engine._C` is not needed: in the container the reduce-scatter takes the `all_to_all` path (pure NCCL data movement
plus a torch fold), which is the same tree as the IPC kernel.

## Rules

- **Unmodified software.** Change no file in the image, in `<RLK>` or in this folder. Pass only the arguments written here.
- **Idle, exclusive hardware** (`--exclusive`, both nodes). `node_entry.sh` stops with rc 96 if a GPU is busy.
- **Failures are results.** Never change a script, a bound or a config to make a stage pass. Move a failed run
  unchanged to `not-green-attempts/ink56-ws2-<stage>-<TAG>/` and rerun only with a new `TAG`. An OOM is a result.
- **Never relax a security setting.** Push only the results branch. No PR, no comment.

Same NCCL setting as the native Miles H100 runs on every two-node stage: `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`.
The strict arms use the arithmetic contract the owner session names: pass `WS2_ARITH=<v2|v3>` in `--export`
(recorded in each run's `launch_env.txt`); both arms of a comparison always share it.
Ray is external (started by `node_entry.sh` without any `RL_KERNEL_INKLING2_*`; each run sets them for its own job and
the bootstrap copies them into that job's runtime_env). Recipe deviations, identical in every arm (`launch_env.txt`):
`ScriptArgs(num_nodes=2, num_gpus_per_node=4)` plus `--expert-model-parallel-size 8 --rollout-num-gpus-per-engine 1
--sglang-mem-fraction-static 0.80`.

## Inside an allocation you already hold (no job submission)

The stages below are written as `sbatch` commands, but every one of them also runs inside an existing 2 x 4 H100
allocation (`--exclusive`), from that allocation's shell (outside any container), without submitting anything.

```bash
export WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0
scontrol show hostnames "$SLURM_JOB_NODELIST"      # node-a, node-b

# W0 and W3: one node each (the node's 4 GPUs), here in parallel, one per node
TAG=r1 bash $THIS/scripts/in_alloc_1node.sh <node-a> $THIS/scripts/w0_preflight.sh   > w0-r1.log 2>&1 &
TAG=r1 bash $THIS/scripts/in_alloc_1node.sh <node-b> $THIS/scripts/w3_tp_readback.sh > w3-r1.log 2>&1 &
wait

# W1 and W2: both nodes; one at a time, after W0 / W3 have finished
TAG=r1 bash $THIS/scripts/run_stage.sbatch $THIS/scripts/w1_repro.sh
TAG=r1 bash $THIS/scripts/run_stage.sbatch $THIS/scripts/w2_sync.sh
```

- `in_alloc_1node.sh <node> <stage>` starts one job step on that node (`srun -N1 -n1 -w <node> --gres=gpu:4`, Miles
  image, the same mounts and run directory as `run_1node.sbatch`). W0 and W3 need the whole node idle, all 4 GPUs:
  never share the node with another stage (for example the single-GPU INK-56 stages). `gpu_idle_check.sh` checks all
  4 GPUs (pyxis may expose every GPU of the node, `NVIDIA_VISIBLE_DEVICES=all`): exactly 4 visible, none above 1 GiB,
  otherwise rc 96 and nothing runs.
- `run_stage.sbatch` run with `bash` (its `#SBATCH` lines are then comments) starts one step on both nodes of the
  allocation (`srun --ntasks-per-node=1`), and `node_entry.sh` does the same as in a submitted job: idle check on
  each node (rc 96), external Ray, `NCCL_EXTRA`.
- Run directories, gates and the return layout are the same as with the `sbatch` commands.
- `WS2_*` variables set on the command line (`WS2_ARMS`, `WS2_ARITH`, `WS2_TPS`, ...) reach the stage even when the
  allocation shell carries `SLURM_EXPORT_ENV=NONE`: each launcher writes them to `<run dir>/.ws2_vars.sh`, the
  container step sources it, and the launcher deletes it at the end.
- Two-node stages put the NCCL and Gloo bootstrap sockets on the interface that routes to the Ray head
  (`route_ifname.py`; `WS2_SOCKET_IFNAME=auto`, the default). On multi-homed nodes NCCL's own pick can be an address
  the other node cannot reach (a 2 x 4 B200 run failed at trainer init with `No route to host`). `WS2_SOCKET_IFNAME=off`
  leaves the choice to NCCL / Gloo; an interface name forces it; `NCCL_SOCKET_IFNAME` in `NCCL_EXTRA` wins. The name
  is not written to the run directory: `socket_ifname_node<N>.txt` records only how it was chosen, and
  `nccl_env_node<N>.txt` shows `NCCL_SOCKET_IFNAME=<set>`.
- Status: run on B200 (allocations of 1 x 4 and 2 x 4 GPUs, batch shell with `--export=NONE`). W0 on one node, and
  W0 on node-a in parallel with W3 on node-b, were green. W1 on both nodes first failed at the NCCL bootstrap
  (`No route to host`) and ignored `WS2_ARMS`; with the two fixes above it ran only `s1a` / `s1b` and passed (see
  "Two-node limits"). H100 then ran W0, W1, W2 and W3 this way (results branch). If `in_alloc_1node.sh` or
  `run_stage.sbatch` fails before a stage starts, report its output and stop.
- Miles copies the head node's `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` into the job's runtime_env, so every
  worker uses the head's interface name. If the two nodes name their routed interface differently, pass
  `WS2_SOCKET_IFNAME=off`. Miles also prints that runtime_env in each `train.log`: redact it with the IPs.

## W0. Preflight and unit tests (1 node x 4 H100, ask 1 h)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1 --time=01:00:00 <THIS_DIR>/scripts/run_1node.sbatch <THIS_DIR>/scripts/w0_preflight.sh
```

Pass (`<WORK>/ink56-ws2/runs/w0_preflight-<TAG>/`): `identity.txt` shows `rlk_head` = the handoff branch head,
`rlk_status []`, `miles 1e1d3fe8...`, 4 x `NVIDIA H100 ... 9.0`; `pytest cpu rc=0`; every `pytest test_inkling2_ep_<n> rc=0` and `pytest test_inkling2_fsdp_<n> rc=0` for n = 4, 2, 1 (EP
reduce-scatter equals the fixed tree of the gathered buffers; FSDP2: two runs bitwise equal, visit fold equals the
untied reference in both orders, the default path differs only on the looped layers). IPC tests skip (no `_C` in the
image). `bench_rs.txt`: one JSON line, ms per call of NCCL vs the all_to_all tree at 16 / 110 / 512 / 1850 MiB; report
as is (that is the cost of the cross-node path).

## W1. Reproducibility, hooks off vs on (2 x 4 H100, ask 4 h)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1,NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0 --time=04:00:00 <THIS_DIR>/scripts/run_stage.sbatch <THIS_DIR>/scripts/w1_repro.sh
```

Eight trainer-only runs of 2 optimizer steps on fixed input (`--load-debug-rollout-data`, the B200 rollout 0 as rollout 0
and 1), each with per-rank gradient (before `optimizer.step`) and parameter (after) digests:

| arm | model | hooks | data |
|---|---|---|---|
| n0a, n0b | native | off | 256 samples |
| n1a, n1b | native | on | 256 samples |
| s0a, s0b | strict | off | 16-sample slice (two mixed-reward prompt groups) |
| s1a, s1b | strict | on | 16-sample slice (two mixed-reward prompt groups) |

`gates.txt` / `gates.json` (from `scripts/gates.py`):

| gate | pass when |
|---|---|
| `repro_strict_hooks_on` | `cmp_s1a_s1b.json`: every rank, both steps, every gradient and parameter digest equal; both runs rc 0 with 2 steps and a non-zero gradient (`grad_sample_max_abs` > 0) |
| `hooks_installed` | in every hooked arm all 8 ranks installed; reduce-scatter calls > 0; visit folds > 0; `unflushed` 0 |
| `info_*` | measured only (native and hooks-off reproducibility; `n0a_n1a`, `s0a_s1a` show the hooks change numerics) |

Known B200 flake: the first strict run in a fresh run directory can stop in Inductor with `CUDA driver error: device
kernel image is invalid` while all 8 ranks fill the empty shared `triton/` cache at once (B200 W1 rerun: `s0a`; the
next arms, warm cache, ran clean). Report it; the gate needs only `s1a` and `s1b`.

Also report per arm `actor_train_time`, `peak_mem_gib` (from `gpu_mem_node*.csv` in the arm's window) and
`counters.peak_held_gib` (extra memory of the visit fold).

## W2. Weight sync checked after every update (2 x 4 H100, ask 3 h)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1,NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0 --time=03:00:00 <THIS_DIR>/scripts/run_stage.sbatch <THIS_DIR>/scripts/w2_sync.sh
```

Real GRPO, 3 rollouts of 4 prompts x 8 samples (global batch 32); Miles pushes weights after every step but the
last, so 2 checked updates per run. `sync` (native, hooks
on, `WEIGHT_SYNC_CHECK=enforce`) must pass `weight_sync_every_update`: rc 0, every `weight-sync-rank*.jsonl` line `ok`
for all 8 ranks and at least 2 versions, `matched` 574 per check (the text parameters of one TP1 engine),
`missing_on_engine` empty. `sync_s` (strict arm, `record`) is informational. Report `hash_seconds_mean` and
`readback_seconds_mean`.

## W3. SGLang TP readback (1 node x 4 H100, ask 1 h 30 min)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1 --time=01:30:00 <THIS_DIR>/scripts/run_1node.sbatch <THIS_DIR>/scripts/w3_tp_readback.sh
```

(W3 needs no Ray; it launches `sglang.launch_server` itself, memory fraction 0.80.) TP1, TP2, TP4 one after another; pass: `tp2_readback_qualified` and
`tp4_readback_qualified` true (every TP rank `matched` > 0, no mismatch, `qualify_tp_ep` status `qualified`). A
mismatch list is a result: report `tp*.json` as is.

## Two-node limits (read before judging W1/W2 on H100)

- The CUDA-IPC fixed-tree reduce-scatter (`DeterministicCollective`) works only inside one host. On 2 x 4 the dense
  FSDP group (8 ranks, both nodes) takes the all_to_all path: NCCL moves the slices unchanged and every rank folds
  them in the same balanced tree, at the cost of one input-sized receive buffer and one local fold per
  reduce-scatter (W0 `bench_rs.txt`). The recipe runs EP8 (`--expert-model-parallel-size 8`), so the expert FSDP
  group has one rank (`local` path, no reduce-scatter).
- The EP8 token exchange spans both nodes; NCCL only moves rows, and the backward slot fold is local and
  topology-independent.
- Measured on B200: the strict hooks-on W1 arm run on 2 x 4 nodes (in-allocation path) equals the same arm run on one
  8-GPU node bit for bit: both 2 x 4 runs (`s1a`, `s1b`) match the single-node `s1a` on all 670 gradient and
  parameter tensors, all 8 ranks, both steps, with the same input files (both used the all_to_all path). Moving from
  one node to two changes no bit of the hooked training step.
- Native Miles keeps its own non-deterministic kernels (flex-attention backward); W1 measures, but does not gate,
  native reproducibility.

## B200 dry run (reference, `reference/`)

The same stage scripts on one 8 x B200 node (`NODES=1 GPN=8`, the unchanged recipe arguments: EP8, TP1 engines at
memory fraction 0.55), inside the Miles image, on exactly this branch's code. Outputs are in `reference/b200-*`.

| stage | result |
|---|---|
| W0 | CPU tests 32 passed; FSDP2 test 5 passed on 8, 2 and 1 GPUs; EP test passed on 8 and 2 GPUs (the 1-GPU run skips by design) |
| W0 bench | ms per reduce-scatter, NCCL vs all_to_all tree: 16 MiB 0.06 / 0.10, 110 MiB 0.19 / 0.30, 512 MiB 0.79 / 1.19, 1850 MiB 2.54 / 4.05 |
| W1 strict, hooks on | `s1a` = `s1b` bitwise: all 670 gradient and parameter tensors on all 8 ranks, both steps (max sample gradient 2.6e-3); actor time 171 / 162 s vs 181 / 163 s hooks off; peak 92.3 vs 90.0 GiB |
| W1 native, hooks on | `n1a` = `n1b` bitwise (670 tensors, both steps); actor time 154 / 85 s vs 148 / 85 s hooks off; peak 100.2 vs 97.9 GiB |
| W1 hooks off | native (`n0a` = `n0b`) is also bitwise reproducible on one B200 node; hooks change the bits (`n0a` vs `n1a`: 666 of 670 gradients differ at step 1, sample max abs 4e-6), as the fixed order and the FP32 visit fold intend |
| W1 counters | per rank per step: every FSDP2 reduce-scatter on the all_to_all path; 404 core parameters folded (260 with 3 visits, 144 controller weights with 2), 0 unflushed; 96 TorchTitan Linears switched off in-place WGRAD; fold peak 7.0 GiB held per rank |
| W2 | 2 checked updates (versions 2, 3) on all 8 engines: 574 of 574 parameters equal, 0 missing, 0 engine-only, 422 vision tensors skipped by the text-only engine; one digest per version across ranks; 0.21 s hashing and 0.15 s readback per update |
| W3 | TP1, TP2, TP4: every rank 574 of 574 parameters equal (SGLang resolves EP = TP here: attention TP-sharded, experts EP-sharded; packed `qkvr` pad rows are zero); `qualify_tp_ep` `qualified` for TP2 and TP4 |

The two-node launch layer and the cross-node all_to_all reduce-scatter / EP8 exchange were later run on 2 x 4 B200
(the in-allocation status above and "Two-node limits").

## Return

Branch `handoff/h100-ink56-strict-results-20261204` (shared by the INK-56 handoffs, so every path here carries the
`ink56-ws2-` prefix): folders `results/ink56-ws2-W0/`, `results/ink56-ws2-W1/`, `results/ink56-ws2-W2/`,
`results/ink56-ws2-W3/`, plus `results/ink56-ws2-SUMMARY.md` (one line per gate). Each folder holds the whole run
directory except
`triton/`, `tmp/`, `*/out/` and model weights; keep `*/digests/*.jsonl`, `ray_logs*/`,
`gpu_mem_node*.csv`, `nccl_env_node*.txt`, `strict_env_at_ray_start_node*.txt`, `gates.json`, `gates.txt`, and the job's
`exp-<id>.out` renamed `job.out`. Failed attempts go to `not-green-attempts/ink56-ws2-<stage>-<TAG>/`.

Before pushing: **redact** cluster, partition, account, job ids, node names, user names, `/home/...`, `/data/...`,
`<WORK>`, IP addresses, interface names, email, UID/GID and PCI bus ids in text files (hosts become `node-a` /
`node-b`). The `digests/*.pt` leading-value samples (about 2 GB for W1) stay on the H100 side: push
`pt-sha256.txt` (path, bytes, sha256 of every `.pt`) and only `rank0-grad-step1.pt` / `rank0-param-step2.pt` of
`s1a` and `n1a` (W1) and `rank0-grad-step2.pt` / `rank0-param-step2.pt` of `sync` (W2), byte for byte. Every gate and
comparison reads the JSONL; the `.pt` files only size a difference that the JSONL already shows. `git add -f` the
logs; `git commit -s`, no AI attribution lines.

## Files

- `scripts/run_stage.sbatch`, `node_entry.sh`, `gpu_idle_check.sh`, `lib_train.sh`: launch layer (2 x 4, external Ray);
  `scripts/run_1node.sbatch`: one node x 4 for W0 / W3; `scripts/in_alloc_1node.sh`: W0 / W3 on one chosen node of an
  allocation already held; `scripts/route_ifname.py`: the local interface that routes to the Ray head.
- `scripts/ws2_env.sh`: the WS2 / strict switches for one launch.
- `scripts/w0_preflight.sh`, `w1_repro.sh`, `w2_sync.sh`, `w3_tp_readback.sh`: stages. `cmp_digests.py`, `gates.py`,
  `slice_rollout.py`, `bench_rs.py`: checks.
