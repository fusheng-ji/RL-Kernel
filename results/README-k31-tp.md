# H100 handoff: Kimi-K3.1 TP placement matrix, SM90 cells (2026-12-07)

## Why

RFC RL-Align/RL-Kernel#924 item 31 (`tp2_tp4_tp8`): the TP1/TP2/TP4/TP8 outputs of a Kimi-K3.1 chain (KDA, DSA,
dense and shared-expert MLP, AttnRes, lm_head + selected logp) must equal TP1 bit for bit. Each TP size runs on
its own NCCL groups. On B200 this is done: every strict cell is bitwise on 1 and 2 nodes.

Some strict kernels exist only on SM90 and are not covered by B200:

* #956 gated-MLA projections;
* the #957 DSA indexer;
* the sm_90a det_gemm TMA path;
* cuBLASLt no-split-K.

This handoff qualifies them on H100. H100 bits are their own qualification: never compare them with B200 bits.
The strict GEMM is a BF16-leaf det tree (FP32 inside each 32-wide K leaf, BF16 leaf and merge nodes), and the
`mma.sync` leaves are not claimed equal across architectures.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit, i.e. the feature branch
`k31/item31-tp-matrix`. It contains local merges of the open K3.1 PRs it builds on.

**Scripts:** use only these:

* `benchmarks/kimi_k31_tp_sm90_probe.py`
* `benchmarks/kimi_k31_tp_matrix.py`
* `benchmarks/plot_kimi_k31_tp_matrix.py`
* `tests/validation/distributed/test_k31_tp_matrix.py`

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; test file | 4 H100, node-a | 25 min |
| **T1** | SM90 probe P1-P5 | 1 H100, node-a | 5 min |
| **T2** | TP1/TP2/TP4 matrix on 4 GPUs per node, DP replicas on both nodes | 2 x 4 H100, exclusive | 20 min |
| **T3** (optional) | prior-art cases at TP1/TP2/TP4 | 2 x 4 H100, exclusive | 10 min |

Order: T0 -> T1 -> T2 -> T3. T0 and T1 need only node-a.

**Not covered:** TP8. A TP group must stay inside one node, because the IPC collective needs it. With 4 GPUs per
node, `--tp 8` fails closed (`TP groups must stay inside one node`). Do not try to work around that.

## Rules

Same as the other handoffs:

* Clean tree before and after. GPUs idle at start. Install nothing.
* No NCCL variables, except the interface pin and `NCCL_RUNTIME_CONNECT=0` for T2/T3 if multi-node init needs them.
* Report failures as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-31-tp-results-20261207`.
* Redaction as before. Nothing pushed may contain host names, node numbers, job ids, user names, absolute
  paths, PCI ids or GPU UUIDs.
* Commit with `git commit -s`. No AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-31-tp-20261207
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/k31-31-tp-20261207/README.md > <OUT>/README-k31-tp.md
```

## T0: build and tests (4 GPUs of node-a)

`setup.py` targets the visible GPU's architecture. Build on the H100 node with ninja on `PATH`.
`KERNEL_ALIGN_DET_GEMM_SM90=1` is the switch this handoff needs. It adds the sm_90a gencode and defines
`RL_KERNEL_ENABLE_SM90`, which compiles the det_gemm TMA path (`det_gemm_sm90_compiled()`). Do not use
`KERNEL_ALIGN_FORCE_SM90=1` instead: it builds other SM90 sources but leaves `det_gemm_sm90_compiled()` False.
The #956 gated-MLA kernels are Triton, and the #957 indexer and the cuBLASLt route (P5) need no flag.

**Correction (2026-12-08):** the first version of this README said `KERNEL_ALIGN_FORCE_SM90=1`. That was wrong,
and the T0 build that followed it correctly reported `det_gemm_sm90_compiled()` False. Rebuild in a clean
checkout (or after `python setup.py clean`) with the command below.

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), _C.__file__, _C.det_gemm_sm90_compiled())" > <OUT>/T0/env.txt
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/validation/distributed/test_k31_tp_matrix.py > <OUT>/T0/tests.txt 2>&1
```

**Expected:**

* `_C.__file__` is inside `<RLK>`, and `det_gemm_sm90_compiled()` prints `True`.
* Every test passes.
* `test_reduced_chain_tp_matrix_bitwise_and_fault_localized` spawns 4 ranks on 4 GPUs (TP1/2/4). It checks three
  things:
  * strict is bitwise against TP1;
  * the injected fault is localized to layer 1 `o_proj`, owner rank TP-1;
  * the IPC fixed tree equals the software tree.

**B200 reference** (8 GPUs, this code): 30 passed.

## T1: SM90 probe (1 H100)

```bash
cd <RLK>
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \
  python benchmarks/kimi_k31_tp_sm90_probe.py --out <OUT>/T1/h100-probe.json > <OUT>/T1/probe.log 2>&1
```

| Cell | What | Pass |
|---|---|---|
| P1 | `gated_mla_qkv_proj` heads-local vs the TP1 heads slice (TP2/4/8) | `P1_q_absorbed_heads_bitwise` and `P1_replicated_q_lora_kv_bitwise` true |
| P2 | `gated_mla_output_gate_proj` (fused `o_proj`): partials + fixed tree vs TP1 | **reported**. 0 mismatches means the fused GEMM is K-prefix consistent; otherwise it is a finding (`o_proj` must leave the fused op for TP). Not a failure of this handoff. |
| P3 | indexer run-to-run, and query-chunked vs whole | 0 mismatches |
| P4 | det_gemm TMA (sm_90a) row-parallel + fixed tree vs canonical TP1 | `P4_tma_tree.mismatched == 0` for every op and TP. `P4_vs_unchunked_tp1` > 0 only for `dense.down_proj` (K = 33792). |
| P5 | cuBLASLt no-split-K row-parallel vs full K | **reported** (drift expected: no canonical chunking) |

**B200 reference:** P4 (`--det-gemm-only` on sm_100a) is bitwise for every op. Unchunked dense `down_proj` differs
in 2,755,445 of 3,670,016 elements.

## T2: matrix on 2 x 4 H100

Same launcher as the other 2-node handoffs (one torchrun per node, c10d rendezvous on node-a):

```bash
cd <RLK>
torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint <NODE_A>:<PORT> --rdzv-id k31tp \
  benchmarks/kimi_k31_tp_matrix.py --tp 1,2,4 --out <OUT>/T2/matrix > <OUT>/T2/run.log 2>&1
python benchmarks/plot_kimi_k31_tp_matrix.py <OUT>/T2/matrix/summary.json <OUT>/T2/charts
```

Every TP group stays inside a node. The DP replicas on node-b are compared with TP1 on node-a.

**Pass:**

* `run.log` ends with `strict cells N all bitwise equal: True`.
* Every `collective_tree_check` entry in `summary.json` is true.
* TP3 and TP16 appear as rejected under `unsupported_topologies`.
* The negative controls drift (NCCL is bitwise at TP2 only), and the fault cells name layer 1 `o_proj`, owner TP-1.

The DSA cell here is the portable path, the same as on B200. The strict #956/#957 kernels are covered by T1.

## T3 (optional): prior-art cases

```bash
torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint <NODE_A>:<PORT> --rdzv-id k31tppa \
  benchmarks/kimi_k31_tp_matrix.py --tp 1,2,4 --cases strict,pa_sglang_det_reduce,pa_vllm_bi_gemm \
  --repeats 1 --out <OUT>/T3/pa > <OUT>/T3/run.log 2>&1
```

`pa_vllm_bi_gemm` needs vLLM in the environment. If it is missing, run only `strict,pa_sglang_det_reduce` and
say so.

**Expected:** strict is bitwise, and both prior-art cases drift at TP4 (SGLang order may be bitwise at TP2).

## Return

Push to `handoff/h100-k31-31-tp-results-20261207`:

* `results/T0/` (env.txt, tests.txt, build.log tail);
* `results/T1/h100-probe.json`;
* the summaries and charts of T2/T3 (no `cells/*.pt`);
* the run logs.

Strip host names and paths first.
