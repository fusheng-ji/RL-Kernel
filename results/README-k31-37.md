# H100 handoff: Kimi-K3.1 single-node to multi-node layout matrix (2026-12-08)

## Why

RFC RL-Align/RL-Kernel#924 item 37 (`single_to_multinode_matrix`, draft PR #1004). One
logical batch of a Kimi-K3.1 chain must give the same bits on every supported layout
and rank placement, from one node to two. The layouts are TP, PP, CP, EP, SP and mixed
cells; placements are contiguous, reversed inside a node, node order reversed,
round-robin over nodes, or shuffled. The reference is the single-node
TP1/PP1/CP1/EP1 run on rank 0. Every cell, and every DP replica of it, must equal that
reference bit for bit:

* selected logp and LSE;
* every op-boundary fingerprint.

On B200 (8 GPUs per node) this is done: 143 strict cells on 1, 2 and 4 nodes are bitwise.
This handoff runs the matrix on SM90. That covers the sm_90a det_gemm TMA path in every
GEMM of the chain, and the IPC fixed tree on Hopper. H100 bits are their own
qualification: never compare them with B200 bits.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit. It is
`dcf4b6634`, the feature branch `k31/item37-multinode` of PR #1004 plus one commit that adds the
4-GPU-per-node plan. It contains local merges of the open K3.1 PRs it builds on (items
31, 32, 33, 35, #976, #977).

**Scripts:** use only these:

* `benchmarks/kimi_k31_multinode_matrix.py`
* `benchmarks/plot_kimi_k31_multinode_matrix.py`
* `tests/validation/distributed/test_k31_multinode_matrix.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **M0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; the test file | 4 H100, node-a | 30 min |
| **M1** | 1-node matrix, 4 ranks (writes the reference) | 4 H100, node-a | 45 min |
| **M2** | 2-node matrix, 2 x 4 ranks, compared with M1's reference | 2 x 4 H100, exclusive | 45 min |
| **M3** | charts from M1 + M2 (CPU) | any | 5 min |

Order: M0 -> M1 -> M2 -> M3. M2 needs M1's output directory. Every task ends by
allocation end - 20 min.

**Not covered:**

* The 4-node part of the matrix (needs 4 nodes).
* The default routed FFN 3072 (see Memory); the H100 run uses 1024.
* Cells wider than one 4-GPU node inside a node (TP8 / EP8 / PP8 / CP8 within one node).
  The 4-GPU plan places them across the two nodes instead.
* #956 / #957 strict DSA kernels and the SM90 MXFP4 experts. The matrix uses the
  portable DSA path and the BF16 reference experts; items 31 and 32 cover those kernels
  in their own handoffs.

## Rules

Same as the other K3.1 handoffs:

* Clean tree before and after. GPUs idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-37-multinode-results-20261208`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names,
  absolute paths, PCI ids, GPU UUIDs or the hostname md5 prefix.
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print
`dcf4b6634ec3998790eb46950889bdff2ea1e35d`; stop if it does not.

**Environment.** The H100 RL-Kernel environment: torch 2.13.0+cu130, CUDA 13.0, Triton
3.7.1 (as for items 31 and 32). If it is missing, use any torch 2.13/2.14 + Triton 3.7/3.8
environment that builds `_C`, and say which.

**Compile caches.** Use node-local, run-unique Triton and Inductor caches; a cache on the
shared file system races between ranks. Run this once per task on every node, before
the task's commands:

```bash
C=/tmp/k31mm-$(date +%s)-$$; mkdir -p $C/triton $C/inductor
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
```

**NCCL.**

* M0 and M1: no NCCL variables.
* M2: the cluster's interface pin (`NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`) plus
  `NCCL_RUNTIME_CONNECT=0` are allowed.
  * Record the values (interface names only) in `M2/launch_env.txt`.
  * If bootstrap hangs, retry once with `NCCL_P2P_PXN_LEVEL=0` added.

**Memory.** The full-geometry MoE fixtures hold the whole 896-expert BF16 bank on every rank: about 59 GB at the default routed FFN 3072, which with the chain weights and activations leaves too little headroom on an 80 GB card. M1 and M2 therefore run with `--routed-ffn 1024` (bank about 20 GB). M2 must use the same value as M1: the reference files do not record it, so a mismatch would show up as drift in every MoE cell, not as a rejection. Every cell reports `peak_gib_max_rank` in `summary.json`; put the largest in RESULTS.md. If a cell still fails with CUDA OOM, keep the log, report it and do not lower the value further.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-37-multinode-20261208
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect dcf4b6634ec3998790eb46950889bdff2ea1e35d
git show FETCH_HEAD:h100-handoff/k31-37-multinode-20261208/README.md > <OUT>/README-k31-37.md
```

## M0: build and tests (4 GPUs of node-a)

`setup.py` targets the visible GPU's architecture. Build on the H100 node with ninja on
`PATH`. `KERNEL_ALIGN_DET_GEMM_SM90=1` compiles the sm_90a det_gemm TMA path. Do not use
`KERNEL_ALIGN_FORCE_SM90=1` instead: it leaves `det_gemm_sm90_compiled()` False.

```bash
cd <RLK>   # caches exported as above
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/M0/build.log 2>&1
python -c "import torch, triton; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), _C.__file__, _C.det_gemm_sm90_compiled(), triton.__version__)" > <OUT>/M0/env.txt
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/validation/distributed/test_k31_multinode_matrix.py > <OUT>/M0/tests.txt 2>&1
```

**Expected:**

* `_C.__file__` is inside `<RLK>`, and `det_gemm_sm90_compiled()` prints `True`.
* Every test passes, and none is skipped. The 5 GPU tests run on one GPU:
  * the item 37 chain reproduces item 31's TP1 chain;
  * the routed chain is run-to-run bitwise;
  * the CP KDA state relay equals the one-pass recurrence (CP2, CP4);
  * item 35's TP1 chain equals the item 37 TP1 chain in logp and LSE.

**B200 reference** (this code): queued on B200 when this handoff was written; it is not needed to judge the H100 run.

## M1: 1-node matrix (4 GPUs of node-a)

```bash
cd <RLK>   # caches exported as above
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/M1 --routed-ffn 1024 > <OUT>/M1/run.log 2>&1
```

The runner first checks that every rank sees the same GPU, capability and local world.
With 4 ranks it selects the 4-GPU plan by itself. Rank 0 writes the reference files
`<OUT>/M1/reference/*.pt` (M2 needs them) and `<OUT>/M1/summary.json`.

**Pass:**

* `run.log` has `world 4 (1 nodes): strict cells 48, all bitwise: True`.
* No cell has status `error`.
* The 6 controls are all detected or rejected:
  * `nc_fault_bitflip` drifts at layer 2 `o_proj.weight_t`, owner logical rank 3
    (pp1 tp1);
  * `nc_nccl_reduce` (TP4) drifts at layer 0 `kda.o_proj_reduced`, unless NCCL happens
    to be bitwise at TP4 on this machine; report it either way;
  * `nc_pp_wire_flip` drifts at layer 2 `attn_res.attn_mix`, with the PP hand-off
    digests unequal;
  * `nc_cp_kda_zero_init` drifts at layer 0 `kda.recurrence`;
  * `nc_layout_disagree` is rejected with `layout_disagreement`;
  * `nc_sp_fault_rs_row` drifts at layer 1 `kda.o_proj_reduced`, owner SP rank 3.
* Every entry of `rejected_layouts` in `summary.json` has `"result": "rejected"`.

**B200 reference** (this code, one B200 node with 4 GPUs visible): queued on B200 when this handoff was written; it is not needed to judge the H100 run.

## M2: 2-node matrix (2 x 4 H100)

One `torchrun` per node, 4 processes each, with the c10d rendezvous on node-a. M1's
output directory must be readable from both nodes, or at least from node-a, whose rank 0
loads the reference.

```bash
# on node-a and on node-b (same command); NCCL settings as under Rules, recorded in M2/launch_env.txt;
# each node exports its own node-local caches as above
cd <RLK>
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --nnodes 2 --nproc-per-node 4 \
  --rdzv-backend c10d --rdzv-endpoint <NODE_A_ADDR>:29537 --rdzv-id k31mm \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/M2 --reference <OUT>/M1 --routed-ffn 1024 \
  > <OUT>/M2/run-$(hostname -s | md5sum | cut -c1-6).log 2>&1
```

Before pushing, rename the two logs to `run-node-a.log` and `run-node-b.log`; the md5
prefix counts as a host name.

**Pass:**

* The node-a log has `world 8 (2 nodes): strict cells 40, all bitwise: True`.
* No cell has status `error`.
* In `summary.json`, cells with groups across nodes exist for TP, CP, EP and PP (see
  `info.inter_node`). The TP8 and round-robin TP4 cells use `nccl_gather`; the SP8 and
  round-robin SP4 cells use SP groups across nodes.
* The 5 controls are all detected:
  * the fault drifts at layer 2 `o_proj.weight_t`, owner node 1, logical rank 7;
  * the NCCL reduce is TP8 across nodes;
  * the PP wire flip drifts at stage 1 on node 1;
  * the dropped KDA relay is CP4 round-robin;
  * the SP row fault is SP4 round-robin, owner node 1.

**B200 reference** (this code, 2 B200 nodes with 4 GPUs each): queued on B200 when this handoff was written; it is not needed to judge the H100 run.

## M3: charts

```bash
cd <RLK>
python benchmarks/plot_kimi_k31_multinode_matrix.py <OUT>/charts <OUT>/M1/summary.json <OUT>/M2/summary.json
```

(Needs matplotlib. If the environment has none, skip M3 and say so; the charts can be
made from the summaries later.)

## Return

Push to `handoff/h100-k31-37-multinode-results-20261208`:

* `results/M0/`: env.txt, tests.txt, and the last 50 lines of build.log;
* `results/M1/` and `results/M2/`: `summary.json`, the run logs and
  `reference/*.json`. Not `cells/` and not `reference/*.pt`;
* `results/charts/`;
* `results/RESULTS.md`, a table with these columns:
  * task;
  * strict cells / all bitwise;
  * controls detected or rejected;
  * cells with status `error` (first error line each);
  * the largest `peak_gib_max_rank`;
  * total seconds.

Strip host names and paths first. `summary.json` itself holds no host names or paths
(GPU name, versions and the commit only). Check the logs.
