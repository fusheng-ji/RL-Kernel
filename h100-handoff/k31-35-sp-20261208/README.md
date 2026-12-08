# H100 handoff: Kimi-K3.1 sequence parallelism on 2 x 4 H100 (2026-12-08)

## Why

RFC RL-Align/RL-Kernel#924 item 35 (`sequence_parallel`, draft PR RL-Align/RL-Kernel#1007).

SP runs on the item 31 TP group. Between TP regions the residual stream is token-sharded. Each TP
region starts with a rank-ordered all-gather and ends with a reduce-scatter. The reduce-scatter is
an NCCL all-to-all (transport only) plus item 31's rank-ascending tree: FP32 add, with BF16
rounding at every node. Every SP layout must equal the TP1 non-SP reference bit for bit, in:

- selected logp;
- LSE;
- every boundary fingerprint.

On B200 this is done: 162/162 strict runs bitwise on one 8-GPU node, and 148/148 on two nodes.

No kernel in the SP path is SM90-only, so this run is not a gate for missing SM90 code. It
qualifies the same SP path on Hopper:

- the sm_90a det_gemm TMA tree in every TP region;
- the reduce-scatter and the PP stage handoff on H100 NCCL without NVSwitch;
- EP = SP on 80 GB cards.

H100 bits are their own qualification. The reference (TP1, no SP) is computed in the same run on
the same H100s. Never compare H100 bits with B200 bits.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit. That is PR #1007's branch
`k31/item35-sp` plus one commit, which adds the 4-GPU-node presets `node1x4` / `node2x4` and a
fail-closed check that every SP group fits in one node. The branch contains local merges of the
open K3.1 PRs it builds on (items 31, 32, 33 and #976).

**Scripts:** use only these:

- `benchmarks/kimi_k31_sp_matrix.py`
- `benchmarks/plot_kimi_k31_sp_matrix.py`
- `tests/validation/distributed/test_k31_sp_matrix.py`

**Environment:** the H100 RL-Kernel env (torch 2.13.0+cu130, Triton 3.7.1), the same one item
31's H100 run used. The Miles image is not needed.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env check; SP tests | 4 H100, node-a | 35 min |
| **S1** | `--preset node1x4`: SP2/SP4, controls, prior art, PP2 x TP2-SP, EP = SP | 4 H100, node-a | 40 min |
| **S2** | `--preset node2x4`: TP4-SP on both nodes, PP stage handoff across nodes, EP PP2 x TP4-SP | 2 x 4 H100, exclusive | 30 min |

Order: S0 -> S1 -> S2. S0 and S1 need only node-a, so they can fill a single-node gap. If a stage
hits its cap, stop it, keep the logs, and report it as not finished. Do not rerun it with other
settings.

**Not covered:** SP8. An SP/TP group must stay inside one node, and these nodes have 4 GPUs. The
runner checks this before the first collective and fails closed with `tp_group_crosses_node`.
Do not try to work around it, and do not run the B200 presets `node1` / `node2` here.

**If the node-locality check fails closed in S1 or S2** (`SPLayoutError: [tp_group_crosses_node]`
before the first cell), stop that stage and report it with the log. Do not change the preset,
`--nproc-per-node`, `LOCAL_WORLD_SIZE` or `CUDA_VISIBLE_DEVICES` to get past it. This check uses
`LOCAL_WORLD_SIZE` from torchrun, which must be 4 on every node; anything else means the launch
does not match this README. The same applies to any other `SPLayoutError` (for example
`pp_wire_mismatch`): stop and report, no on-the-spot fixes. S2 may still run after an S1 failure
of this kind, because it is a separate launch; report both.

## Rules

Same as the other handoffs:

- Clean tree before and after. GPUs idle at start. Install nothing.
- No NCCL variables in S0/S1. In S2 only the interface pin (`NCCL_SOCKET_IFNAME`,
  `GLOO_SOCKET_IFNAME`) and `NCCL_RUNTIME_CONNECT=0` are allowed.
- Triton and Inductor caches must be node-local and unique to each run (below). A cache on the
  shared FS loses `.llir`/`.cubin` files when ranks compile concurrently.
- Report failures as they are: keep the log, change nothing.
- Push only the results branch `handoff/h100-k31-35-sp-results-20261208`.
- Redaction as before. Nothing pushed may contain:
  - host names, node numbers, job ids or user names;
  - numeric UIDs/GIDs;
  - absolute paths, PCI ids or GPU UUIDs.
- Commit with `git commit -s`. No AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-35-sp-20261208
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/k31-35-sp-20261208/README.md > <OUT>/README-k31-sp.md
```

The first line printed by `log -1` must be the parent commit:
`feat(kimi-k31): SP matrix presets for 4-GPU nodes, fail closed on node-crossing groups (item 35)`.

Caches, per stage and per node. `<RUN>` is a fresh name for every stage, for example `s1-$(date +%s)`:

```bash
export TRITON_CACHE_DIR=<NODE_LOCAL_TMP>/k31sp-<RUN>/triton
export TORCHINDUCTOR_CACHE_DIR=<NODE_LOCAL_TMP>/k31sp-<RUN>/inductor
```

Remove them after the stage.

## S0: build, env check and tests (4 GPUs of node-a)

`setup.py` targets the visible GPU's architecture, so build on the H100 node with ninja on
`PATH`. `KERNEL_ALIGN_DET_GEMM_SM90=1` adds the sm_90a gencode and compiles the det_gemm TMA path.
Do not use `KERNEL_ALIGN_FORCE_SM90=1` instead: with it, `det_gemm_sm90_compiled()` stays False
(item 31's first H100 attempt).

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/S0/build.log 2>&1
python -c "import torch, triton; from rl_engine import _C; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), _C.__file__, _C.det_gemm_sm90_compiled())" > <OUT>/S0/env.txt
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/validation/distributed/test_k31_sp_matrix.py > <OUT>/S0/tests.txt 2>&1
```

**Gate S0:**

- `env.txt`: `_C.__file__` is inside `<RLK>`, `det_gemm_sm90_compiled()` prints `True`, and
  torch / Triton are 2.13.0+cu130 / 3.7.1.
- Every test in `tests.txt` passes.
- The spawned test runs 4 ranks (TP1/2/4) and checks:
  - strict SP is bitwise vs TP1;
  - the 1-bit reduce-scatter fault is localized to layer 1 `kda.o_proj_reduced`, owned by the
    last SP rank;
  - folding the residual into the tree drifts at layer 0 `layer_out`;
  - the rotated tree is bitwise only at SP2;
  - the PP2 x TP2-SP handoff digests are equal.

If S0 fails, stop and report. S1 and S2 need its build.

## S1: one node, `--preset node1x4` (4 H100 of node-a)

```bash
cd <RLK>
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) \
  torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_sp_matrix.py --preset node1x4 --out <OUT>/S1/matrix > <OUT>/S1/run.log 2>&1
```

**Gate S1:**

- `run.log` has no traceback.
- `run.log` prints `[k31-sp-matrix] strict cells N all bitwise equal: True`. In
  `summary.json`, every `cells` entry with `case` `strict` has `bitwise_equal` true, 0
  `logp_mismatched_tokens` and `first_drift` null. This covers:
  - TP2/TP4 with and without SP;
  - PP2 x TP2-SP, both even and block-aligned cuts;
  - EP = SP 2/4;
  - EP PP2 x TP2-SP.
- `sp_chain_tp1_vs_item31_tp1` has `bitwise_equal` true for both fixtures (also printed as
  `item31 cross-check`).
- In `collective_check`, every `fixed_tree:*` entry is true.
- All 11 entries under `unsupported_layouts` read `rejected <code>`.
- Every `sp_cp_layout` entry has `exact_cover: true`.
- PP handoff: in every `pp` > 1 cell, `handoff_digests_equal` is true.
- Negative controls:
  - `nc_residual_fused`, `nc_norm_split`, `nc_rank_lse` and `nc_fault_rs_row` drift at SP2 and
    SP4;
  - `nc_fault_rs_row` keeps the logp equal but names layer 1 `kda.o_proj_reduced` and the last SP
    rank;
  - `nc_rs_rotated` is bitwise at SP2 (two operands commute) and drifts at SP4.
- Prior art (`pa_nccl_rs`, `pa_975_fp32_tree`): **reported, not a gate.** On B200 both match at
  SP2 and drift from SP4.

Memory: the EP TP1 reference holds all 896 experts on one GPU (61.7 GiB peak on B200). If it runs
out of memory on 80 GB, keep the log and rerun S1 once with `--families core`. Report both runs.

## S2: two nodes, `--preset node2x4` (2 x 4 H100, exclusive)

Use the same launcher as the other 2-node handoffs: one torchrun per node, with c10d rendezvous
on node-a. Pin the interface and set `NCCL_RUNTIME_CONNECT=0` on both nodes, and use fresh
node-local caches on each node.

```bash
cd <RLK>
NCCL_SOCKET_IFNAME=<IFACE> GLOO_SOCKET_IFNAME=<IFACE> NCCL_RUNTIME_CONNECT=0 \
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) \
  torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint <NODE_A>:<PORT> --rdzv-id k31sp \
  benchmarks/kimi_k31_sp_matrix.py --preset node2x4 --out <OUT>/S2/matrix > <OUT>/S2/run.log 2>&1
python benchmarks/plot_kimi_k31_sp_matrix.py <OUT>/S1/matrix/summary.json <OUT>/S2/matrix/summary.json <OUT>/charts
```

**Gate S2:**

- `run.log` prints `strict cells N all bitwise equal: True`.
- `sp_chain_tp1_vs_item31_tp1` has `bitwise_equal` true for both fixtures.
- The PP2 x TP4-SP and EP PP2 x TP4-SP cells have `stage_nodes` `[[0], [1]]`, and PP4 x TP2-SP
  has `[[0], [0], [1], [1]]`.
- `handoff_digests_equal` is true for all of them, so the stage handoff crosses the node boundary
  bit-exact.
- The TP4-SP DP replicas on node 1 equal the TP1 reference on node 0.

## Return

Push to `handoff/h100-k31-35-sp-results-20261208` under `results/`:

- `README-k31-sp.md`;
- `S0/env.txt`, `S0/tests.txt` and the last 60 lines of `S0/build.log`;
- `S1/matrix/summary.json`, `S1/run.log`;
- `S2/matrix/summary.json`, `S2/run.log` (both nodes);
- `charts/*.png`;
- per stage: start/end times, exit codes, `git status` before and after, and the launch
  environment with the interface name replaced by `<IFACE>`.

Do not push `matrix/cells/*.pt`, the per-rank tensors (several GB); the summaries hold their
fingerprints and comparisons.

Strip host names and paths first. Torch deprecation warnings print the site-packages path, so
drop those lines or replace the prefix with `<ENV>`.
