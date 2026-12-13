# H100 handoff: Kimi-K3.1 multi-node matrix with the SM90 strict kernels (2026-12-13)

## Why

RFC RL-Align/RL-Kernel#924 item 37 (`single_to_multinode_matrix`, PR #1004). The H100
rounds so far (results `46b9abda8`, FFN 1024; `9e8c1f0f6`, FFN 3072) ran the matrix
with the portable DSA path and the BF16 reference experts. The PR lists two SM90-only
paths as not run inside this chain:

* the strict DSA kernels: #956 gated MLA projections and the #957 DSA indexer;
* item 32's MXFP8 x MXFP4 routed experts (`Sm90FusedMoeMlp`, P5 profile).

This round runs the 1- and 2-node matrix with both in place of the portable paths.

The question is unchanged. One logical batch must give the same bits on every layout
and rank placement as the single-node TP1/PP1/CP1/EP1 run on rank 0, in selected logp,
LSE and every op-boundary fingerprint. These bits are their own qualification: never
compare them with B200 bits or with the earlier H100 rounds (different kernels).

**What changes in the chain** (`--dsa sm90_strict --experts sm90mx`):

* DSA layer: Q / KV from #956 `gated_mla_qkv_proj` with a heads-local contract (item 31
  probe P1: bitwise against the TP1 heads slice), NoPE as the strict contract requires.
  Indexer from #957 (`dsa_indexer_project`, `dsa_indexer_scores_prefill`), replicated.
  Top-2048 and the #976 CP merge as before. Sparse attention: per-head FP32 masked
  softmax in the absorbed latent space.
* DSA output: #956 `gated_mla_output_gate_proj` fuses `o_proj`, and its partials are not
  split consistent over TP (item 31 probe P2). So the latent output is gathered over TP
  and every rank runs the fused op on all heads; the DSA layer has no TP reduction.
* Routed experts: item 32's MXFP8 x MXFP4 WGMMA kernel. Its activation is DSv4
  clamp-SwiGLU, not SiTU-GLU (item 32 notes this: it qualifies the strict MXFP4 kernel
  family, not the item 22 kernel). Each EP slice owns its backend with
  `preexpand=False`, as in item 32's own fix (a shared backend ran rank 0 out of memory
  on H100).

**Plan.** The SM90 plan keeps this module's chain cells. It drops the SP cells, the
item 35 cross-check and the SP control, because those run item 35's chain with the
portable DSA. It adds one control: a bit flip in one rank's copy of the DSA layer's
replicated `o_proj` (layer 3).

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`2511ac3eaf3fc2ad5534a5fdd38dc8e45981eadb`: PR #1004's head `3a6f7d16b` plus one commit that adds the two paths
(`feat(kimi-k31): SM90 strict DSA and MXFP4 expert paths in the multi-node matrix`).

**Scripts:** use only these:

* `benchmarks/kimi_k31_multinode_matrix.py`
* `benchmarks/plot_kimi_k31_multinode_matrix.py`
* `tests/validation/distributed/test_k31_multinode_matrix.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` with the det_gemm and MoE SM90 flags; kernel checks; the test file | 4 H100, node-a | 40 min |
| **S1** | 1-node matrix, 4 ranks, `--dsa sm90_strict --experts sm90mx` (writes the reference) | 4 H100, node-a | 45 min |
| **S2** | 2-node matrix, 2 x 4 ranks, same flags, compared with S1 | 2 x 4 H100, exclusive | 45 min |
| **S3** | charts from S1 + S2 (CPU) | any | 5 min |
| **S1d** | only if S1 fails: the two paths one at a time on 1 node | 4 H100, node-a | 60 min |

Order: S0 -> S1 -> S2 -> S3. S2 needs S1's output directory. If S1 fails, run S1d
instead of S2 and S3, then stop and report. Every task ends by allocation end - 20 min.

**Not covered:**

* 4 nodes (no 4-node H100 allocation).
* The SP cells with the strict kernels: item 35's SP chain has only the portable DSA.
* The item 22 SiTU-GLU MXFP4 kernel (unclaimed). The `sm90mx` experts are the DSv4
  clamp-SwiGLU stand-in.

## Rules

Same as the other K3.1 handoffs:

* Clean tree before and after. GPUs idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-37-sm90-results-20261213`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names,
  absolute paths, IP addresses, PCI ids, GPU UUIDs or the hostname md5 prefix. Replace
  absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>`.
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `2511ac3eaf3fc2ad5534a5fdd38dc8e45981eadb`; stop if it does not.

**GPU pinning.** Every step sets its GPUs explicitly: `CUDA_VISIBLE_DEVICES=0,1,2,3`
on node-a for S0, S1 and S1d, and on each node for S2. Record
`nvidia-smi --query-gpu=index,name,memory.used --format=csv` before each step in
`<step>/gpus-before.txt` (no UUIDs or PCI ids); all four GPUs must show (almost) no
memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch
2.13.0+cu130, CUDA 13.0, Triton 3.7.1. If it is missing, use any torch 2.13/2.14 +
Triton 3.7/3.8 environment that builds `_C`, and say which.

**Compile caches.** Use node-local, run-unique Triton and Inductor caches; a cache on the
shared file system races between ranks. Run this once per task on every node, before
the task's commands:

```bash
C=/tmp/k31s9-$(date +%s)-$$; mkdir -p $C/triton $C/inductor
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
```

**NCCL.**

* S0, S1 and S1d: no NCCL variables.
* S2: the cluster's interface pin (`NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`) plus
  `NCCL_RUNTIME_CONNECT=0` are allowed, as in the earlier rounds.
  * Record the values (interface names only) in `S2/launch_env.txt`.
  * If bootstrap hangs, retry once with `NCCL_P2P_PXN_LEVEL=0` added.

**Memory.** No `--routed-ffn` flag: the default FFN 3072. The MXFP4 bank is about a
quarter of the BF16 bank, so expect well under the 60.15 GiB of the FFN 3072 round. Every
cell records `peak_gib_max_rank`. If a cell fails with CUDA OOM, keep the log and report
it; do not lower the FFN.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-37-sm90-20261213
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 2511ac3eaf3fc2ad5534a5fdd38dc8e45981eadb
git show FETCH_HEAD:h100-handoff/k31-37-sm90-20261213/README.md > <OUT>/README-k31-37-sm90.md
```

## S0: build, kernel checks and tests (4 GPUs of node-a)

`setup.py` targets the visible GPU's architecture. Build on the H100 node with ninja on
`PATH`. Both flags are needed:

* `KERNEL_ALIGN_DET_GEMM_SM90=1`: the sm_90a det_gemm TMA path (as in the earlier rounds;
  `KERNEL_ALIGN_FORCE_SM90=1` does not compile it);
* `KERNEL_ALIGN_MOE_SM90=1`: the MXFP8 x MXFP4 expert kernels (`Sm90FusedMoeMlp`).

```bash
cd <RLK>   # caches exported as above
export CUDA_VISIBLE_DEVICES=0,1,2,3
KERNEL_ALIGN_DET_GEMM_SM90=1 KERNEL_ALIGN_MOE_SM90=1 MAX_JOBS=32 \
  python setup.py build_ext --inplace > <OUT>/S0/build.log 2>&1
PYTHONPATH=<RLK> python - > <OUT>/S0/env.txt 2>&1 <<'PY'
import torch, triton
from rl_engine import _C
from rl_engine.backends.cuda.attention import gated_mla
from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp
import rl_engine.ops.attention.dsa_indexer  # noqa: F401
gated_mla.require_backend()
print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("_C", _C.__file__, "det_gemm_sm90", _C.det_gemm_sm90_compiled(), "triton", triton.__version__)
print("moe_sm90", Sm90FusedMoeMlp(preexpand=False).capabilities())
PY
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/validation/distributed/test_k31_multinode_matrix.py > <OUT>/S0/tests.txt 2>&1
```

**Expected:**

* `env.txt`: capability `(9, 0)`; `_C` inside `<RLK>`; `det_gemm_sm90 True`;
  `moe_sm90` prints a dict with `"devices": ["cuda:sm90"]` (no exception). An
  exception here means a flag is missing: stop and report.
* `tests.txt`: `69 passed`, none skipped (the GPU tests run on one GPU).

## S1: 1-node matrix (4 GPUs of node-a)

```bash
cd <RLK>   # caches exported as above
export CUDA_VISIBLE_DEVICES=0,1,2,3
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/S1 --dsa sm90_strict --experts sm90mx \
  > <OUT>/S1/run.log 2>&1
```

Rank 0 writes the reference files `<OUT>/S1/reference/*.pt` (S2 needs them) and
`<OUT>/S1/summary.json`.

**Pass:**

* `run.log` has `world 4 (1 nodes): strict cells 34, all bitwise: True`.
* No cell has status `error`. `summary.json` has
  `"kernel_profile": {"dsa": "sm90_strict", "experts": "sm90mx"}` and
  `"routed_ffn_override": null`; `manifest.kernels.dsa` starts with
  `rlk_k31_dsa_sm90_strict` and `manifest.kernels.routed_experts` with
  `rlk_cuda_strict_p5_sm90_fused_mlp`.
* The 6 controls are detected or rejected:
  * `nc_fault_bitflip` (TP2 x PP2): layer 2 `o_proj.weight_t`, owner logical rank 3;
  * `nc_nccl_reduce` (TP4): drifts (report where);
  * `nc_pp_wire_flip` (PP2): layer 2 `attn_res.attn_mix`, hand-off digests unequal;
  * `nc_cp_kda_zero_init` (CP2): layer 0 `kda.recurrence`;
  * `nc_layout_disagree`: rejected with `layout_disagreement`;
  * `nc_dsa_oproj_bitflip` (TP2, new): drifts at layer 3 or later (the DSA output itself is
    replicated, so the first recorded drift may be a later boundary of layer 3; report it).
* Every entry of `rejected_layouts` has `"result": "rejected"`.

**B200 dry run** (this code with `--dsa emulated --sm90-plan`, BF16 reference experts,
one B200 node with 4 GPUs): `world 4 (1 nodes): strict cells 34, all bitwise: True` (68 replica runs); 0 error cells; the 6 controls as listed (the DSA flip shows first at layer 3 `moe.routed_latent_combine`, downstream of the replicated DSA output); 15 of 15 layouts rejected; peak 62.3 GiB per rank (BF16 bank); 300 s total. The emulation checks the plumbing only; see
"What only H100 can check" below.

## S2: 2-node matrix (2 x 4 H100)

One `torchrun` per node, 4 processes each, with the c10d rendezvous on node-a. S1's
output directory must be readable from node-a, whose rank 0 loads the reference. The
runner refuses a reference written with another profile (`reference_profile_mismatch`).

```bash
# on node-a and on node-b (same command); NCCL settings as under Rules, recorded in S2/launch_env.txt;
# each node exports its own node-local caches as above
cd <RLK>
export CUDA_VISIBLE_DEVICES=0,1,2,3
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --nnodes 2 --nproc-per-node 4 \
  --rdzv-backend c10d --rdzv-endpoint <NODE_A_ADDR>:29537 --rdzv-id k31s92 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/S2 --reference <OUT>/S1 \
  --dsa sm90_strict --experts sm90mx \
  > <OUT>/S2/run-$(hostname -s | md5sum | cut -c1-6).log 2>&1
```

Before pushing, rename the logs to `run-node-a.log` and `run-node-b.log`.

**Pass:**

* The node-a log has `world 8 (2 nodes): strict cells 28, all bitwise: True`.
* No cell has status `error`.
* The 5 controls are detected: the fault at layer 2 `o_proj.weight_t`, node 1,
  logical rank 7; the NCCL reduce at TP8 across nodes; the PP wire flip at stage 1 on
  node 1; the dropped KDA relay at CP4 round-robin; the DSA `o_proj` flip at TP8 (new).

**B200 dry run** (same flags as S1's dry run, 2 B200 nodes with 4 GPUs each): `world 8 (2 nodes): strict cells 28, all bitwise: True` (88 replica runs; cells with a group across nodes TP 6 / CP 6 / EP 6 / PP 10); 0 error cells; the 5 controls as listed (the DSA flip first at layer 3 `moe_shared.situ_glu`); peak 62.3 GiB; 202 s total.

## S3: charts

```bash
cd <RLK>
python benchmarks/plot_kimi_k31_multinode_matrix.py <OUT>/charts <OUT>/S1/summary.json <OUT>/S2/summary.json
```

(Needs matplotlib; if missing, skip S3 and say so.)

## S1d: only if S1 fails

Run each SM90 path alone on node-a, to see which one breaks. Each writes its own
reference, so they need no other run:

```bash
cd <RLK>   # fresh caches as above
export CUDA_VISIBLE_DEVICES=0,1,2,3
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/S1d-dsa --dsa sm90_strict \
  > <OUT>/S1d-dsa/run.log 2>&1
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_multinode_matrix.py --out <OUT>/S1d-experts --experts sm90mx \
  > <OUT>/S1d-experts/run.log 2>&1
```

`--dsa sm90_strict` alone keeps the BF16 reference experts (about 60 GiB per rank, as in
the FFN 3072 round). Report the strict-cell line and the first drift of every failing
cell for both.

## What only H100 can check

The B200 dry run used `--dsa emulated` (native PyTorch ops on full-head weights, sliced
to the local heads) and the BF16 reference experts. It checks the plan, the new layer's
data flow (TP gather of the latent heads, the replicated output, `-inf` indexer scores
through the top-k and the CP merge, the boundary records), the new control, the profile
in the agreement digest / manifest / reference files, and the refusals. It cannot check:

* the #956 / #957 kernels inside the chain: whether the heads-local `gated_mla_qkv_proj`
  stays bitwise across TP / CP / PP / EP layouts and placements in this composite chain,
  and the #957 scores feeding the top-k and the CP merge;
* the `sm90mx` experts inside the chain across EP sizes and placements, with the MXFP8
  activation quantization on every EP slice;
* memory and time with the MXFP4 bank;
* the build with `KERNEL_ALIGN_MOE_SM90=1`.

## Return

Push to `handoff/h100-k31-37-sm90-results-20261213`:

* `results/S0/`: env.txt, tests.txt, gpus-before.txt, and the last 50 lines of build.log;
* `results/S1/` and `results/S2/` (and `results/S1d-*/` if run): `summary.json`, the run
  logs, `gpus-before.txt`, `launch_env.txt` for S2, and `reference/*.json` for S1. Not
  `cells/` and not `reference/*.pt`;
* `results/charts/`;
* `results/RESULTS.md`, a table with these columns: task; strict cells / all bitwise;
  controls detected or rejected; cells with status `error` (first error line each); the
  largest `peak_gib_max_rank`; total seconds.

Strip host names, paths and IP addresses first, and check the logs.
