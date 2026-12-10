# H100 handoff: Kimi-K3.1 multi-node matrix, make-up runs (2026-12-10)

## Why

RFC RL-Align/RL-Kernel#924 item 37 (`single_to_multinode_matrix`, draft PR #1004). The
first H100 round (handoff `3b458fda8`, results `46b9abda8`) passed on 1 and 2 nodes
with `--routed-ffn 1024`. Two parts of the matrix were not run on H100:

* the default routed FFN 3072. The full 896-expert BF16 bank is then about 59 GB per
  rank; the B200 runs of this plan peak at 62.3 GiB per rank, so it fits on the
  93 GiB H100s;
* 4 nodes. No 4-node H100 allocation exists, so the 4-node part stays "not run" in
  this round too.

The question is unchanged. One logical batch must give the same bits on every layout
and rank placement as the single-node TP1/PP1/CP1/EP1 run on rank 0, in selected logp,
LSE and every op-boundary fingerprint. H100 bits are their own qualification: never
compare them with B200 bits, or with the first round's FFN-1024 bits.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`fc8baed2d9a9b329667e94f75cbbd7dd31bb3e55`: PR #1004's head. The matrix and runner code
is the same as in the first round (`dcf4b6634`); the head adds only docs, result JSON
and a plot-title fix.

**Scripts:** use only these:

* `benchmarks/kimi_k31_multinode_matrix.py`
* `benchmarks/plot_kimi_k31_multinode_matrix.py`
* `tests/validation/distributed/test_k31_multinode_matrix.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **N0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; the test file | 4 H100, node-a | 30 min |
| **N1** | 1-node matrix, 4 ranks, default FFN 3072 (writes the reference) | 4 H100, node-a | 45 min |
| **N2** | 2-node matrix, 2 x 4 ranks, FFN 3072, compared with N1 | 2 x 4 H100, exclusive | 45 min |
| **N3** | charts from N1 + N2 (CPU) | any | 5 min |

Order: N0 -> N1 -> N2 -> N3. N2 needs N1's output directory. If N1 fails,
stop and report; run nothing after it. Every task ends by allocation end - 20 min.

**Not covered:**

* 4 nodes, at any FFN (no 4-node H100 allocation).
* #956 / #957 strict DSA kernels and the SM90 MXFP4 experts. The matrix uses the
  portable DSA path and the BF16 reference experts; items 31 and 32 cover those kernels
  in their own handoffs.

## Rules

Same as the other K3.1 handoffs:

* Clean tree before and after. GPUs idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-37-makeup-results-20261210`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names,
  absolute paths, PCI ids, GPU UUIDs or the hostname md5 prefix.
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print
`fc8baed2d9a9b329667e94f75cbbd7dd31bb3e55`; stop if it does not.

**GPU pinning.** Every step sets its GPUs explicitly. N0 and N1 export
`CUDA_VISIBLE_DEVICES=0,1,2,3` on node-a. N2 exports `CUDA_VISIBLE_DEVICES=0,1,2,3` on
each node. Record `nvidia-smi --query-gpu=index,name,memory.used --format=csv` before
each step in `<step>/gpus-before.txt` (no UUIDs or PCI ids); all four GPUs must show
(almost) no memory in use.

**Environment.** The same H100 RL-Kernel environment as the first round: torch
2.13.0+cu130, CUDA 13.0, Triton 3.7.1. If it is missing, use any torch 2.13/2.14 +
Triton 3.7/3.8 environment that builds `_C`, and say which.

**Compile caches.** Use node-local, run-unique Triton and Inductor caches; a cache on the
shared file system races between ranks. Run this once per task on every node, before
the task's commands:

```bash
C=/tmp/k31mk-$(date +%s)-$$; mkdir -p $C/triton $C/inductor
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
```

**NCCL.**

* N0 and N1: no NCCL variables.
* N2: the cluster's interface pin (`NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`) plus
  `NCCL_RUNTIME_CONNECT=0` are allowed, as in the first round.
  * Record the values (interface names only) in `N2/launch_env.txt`.
  * If bootstrap hangs, retry once with `NCCL_P2P_PXN_LEVEL=0` added.

**Memory.** No `--routed-ffn` flag in this round: the default 3072 is the point. Every
cell records `peak_gib_max_rank` in `summary.json`; expect about 62 GiB. If a cell fails
with CUDA OOM, keep the log, report it and do not lower the FFN.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-37-makeup-20261210
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect fc8baed2d9a9b329667e94f75cbbd7dd31bb3e55
git show FETCH_HEAD:h100-handoff/k31-37-makeup-20261210/README.md > <OUT>/README-k31-37-makeup.md
```

## N0: build and tests (4 GPUs of node-a)

`setup.py` targets the visible GPU's architecture. Build on the H100 node with ninja on
`PATH`. `KERNEL_ALIGN_DET_GEMM_SM90=1` compiles the sm_90a det_gemm TMA path. Do not use
`KERNEL_ALIGN_FORCE_SM90=1` instead: it leaves `det_gemm_sm90_compiled()` False.

```bash
cd <RLK>   # caches exported as above
export CUDA_VISIBLE_DEVICES=0,1,2,3
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/N0/build.log 2>&1
python -c "import torch, triton; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), _C.__file__, _C.det_gemm_sm90_compiled(), triton.__version__)" > <OUT>/N0/env.txt
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/validation/distributed/test_k31_multinode_matrix.py > <OUT>/N0/tests.txt 2>&1
```

**Expected:** `_C.__file__` is inside `<RLK>` and `det_gemm_sm90_compiled()` prints
`True`; 61 passed, none skipped (the 5 GPU tests run on one GPU), as in the first
round. B200 reference (this code): 61 passed.

## N1: 1-node matrix (4 GPUs of node-a)

```bash
cd <RLK>   # caches exported as above
export CUDA_VISIBLE_DEVICES=0,1,2,3
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/N1 > <OUT>/N1/run.log 2>&1
```

Rank 0 writes the reference files `<OUT>/N1/reference/*.pt` (N2 needs them) and
`<OUT>/N1/summary.json`.

**Pass:**

* `run.log` has `world 4 (1 nodes): strict cells 48, all bitwise: True`.
* No cell has status `error`. `summary.json` has `"routed_ffn_override": null`.
* The 6 controls are detected or rejected, at the same places as in the first round:
  * `nc_fault_bitflip`: layer 2 `o_proj.weight_t`, owner logical rank 3;
  * `nc_nccl_reduce` (TP4): layer 0 `kda.o_proj_reduced` (report it either way);
  * `nc_pp_wire_flip`: layer 2 `attn_res.attn_mix`, PP hand-off digests unequal;
  * `nc_cp_kda_zero_init`: layer 0 `kda.recurrence`;
  * `nc_layout_disagree`: rejected with `layout_disagreement`;
  * `nc_sp_fault_rs_row`: layer 1 `kda.o_proj_reduced`, owner SP rank 3.
* Every entry of `rejected_layouts` has `"result": "rejected"`.

**B200 reference** (this code, one B200 node with 4 GPUs, FFN 3072): `world 4 (1 nodes): strict cells 48, all bitwise: True`; 0 error cells; the 6 controls at the places listed above; every rejected layout rejected; peak 62.3 GiB per rank; 425 s total.

## N2: 2-node matrix (2 x 4 H100)

One `torchrun` per node, 4 processes each, with the c10d rendezvous on node-a. N1's
output directory must be readable from node-a, whose rank 0 loads the reference.

```bash
# on node-a and on node-b (same command); NCCL settings as under Rules, recorded in N2/launch_env.txt;
# each node exports its own node-local caches as above
cd <RLK>
export CUDA_VISIBLE_DEVICES=0,1,2,3
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --nnodes 2 --nproc-per-node 4 \
  --rdzv-backend c10d --rdzv-endpoint <NODE_A_ADDR>:29537 --rdzv-id k31mk2 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/N2 --reference <OUT>/N1 \
  > <OUT>/N2/run-$(hostname -s | md5sum | cut -c1-6).log 2>&1
```

Before pushing, rename the logs to `run-node-a.log` and `run-node-b.log`.

**Pass:**

* The node-a log has `world 8 (2 nodes): strict cells 40, all bitwise: True`.
* No cell has status `error`.
* The 5 controls are detected, as in the first round: the fault at layer 2
  `o_proj.weight_t`, node 1, logical rank 7; the NCCL reduce at TP8 across nodes; the PP
  wire flip at stage 1 on node 1; the dropped KDA relay at CP4 round-robin; the SP row
  fault at SP4 round-robin, node 1.

**B200 reference** (this code, 2 B200 nodes with 4 GPUs each, FFN 3072): `world 8 (2 nodes): strict cells 40, all bitwise: True`; 0 error cells; the 5 controls at the places listed above; peak 62.3 GiB per rank; 309 s total.

## N3: charts

```bash
cd <RLK>
python benchmarks/plot_kimi_k31_multinode_matrix.py <OUT>/charts <OUT>/N1/summary.json <OUT>/N2/summary.json
```

(Needs matplotlib; if missing, skip N3 and say so.)

## Return

Push to `handoff/h100-k31-37-makeup-results-20261210`:

* `results/N0/`: env.txt, tests.txt, gpus-before.txt, and the last 50 lines of build.log;
* `results/N1/` and `results/N2/`: `summary.json`, the run logs, `gpus-before.txt`,
  `launch_env.txt` for N2, and `reference/*.json` for N1. Not `cells/` and not
  `reference/*.pt`;
* `results/charts/`;
* `results/RESULTS.md`, a table with these columns: task; strict cells / all bitwise;
  controls detected or rejected; cells with status `error` (first error line each); the
  largest `peak_gib_max_rank`; total seconds.

Strip host names and paths first, and check the logs.
