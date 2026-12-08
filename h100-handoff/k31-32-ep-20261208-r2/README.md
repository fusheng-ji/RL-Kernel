# H100 handoff r2: Kimi-K3.1 expert parallelism with the SM90 MXFP4 expert kernel (2026-12-08)

## Why r2

RFC RL-Align/RL-Kernel#924 item 32 (`ep4_ep8_ep16_ep32`). This round reruns r1
(`h100-handoff/k31-32-ep-20261206`, reply 55) on fixed code.

In r1 only K3 (reference experts) passed. K0, K1 and K2 use the SM90 expert kernel
(`--experts sm90mx`), and all three failed. Two bugs in the EP code explain this; both are
fixed in `<RLK>`:

* **Shared-expert rows went to the wrong expert** (fix `eeecece68`). The shared experts
  received their rows token-major (ids `0, 1, 0, 1, ...`). The SM90 grouped kernel reads one
  contiguous row segment per expert, so rows were given to the wrong shared expert, in a
  pattern that depends on the token count. This explains:
  * the K0 split test failing on `out`;
  * the EP = R vs EP = 1 mismatches in K1 and K2.

  Rows are now expert-major. Every expert call also checks that its rows are grouped and
  raises `ungrouped_expert_rows` otherwise. The reference experts pick a weight per row,
  which is why B200 and K3 were unaffected.
* **Rank 0 ran out of memory** (fix `17a1cee3d`). Rank 0's EP slice shared one backend with
  the EP = 1 reference, and its caches are keyed by data pointer. Every switch between the
  two re-expanded about 30 GB of E4M3 weights. Each expert set now owns its backend, which
  runs with `preexpand=False` (no weight scratch; same bytes per the backend).

The layer under test is unchanged from r1: one K3.1 latent-MoE layer (896 routed experts,
top-16, 2 shared) over a real NCCL EP group. EP = R must equal EP = 1 byte for byte in out,
logp, dx, selected ids and the FP32 combine, and the per-rank traces must match the EP = 1
routing.

**Code.** `<RLK>` is RL-Kernel at `eeecece68` (an ancestor of this branch's tip). That is feature branch
`feat/k31-32-ep`, which is PR #984 into `test-kimi-k31` and contains local merges of the open
K3.1 PRs it builds on. **B200 at that commit:** see the line under K0.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **K0** | build `<RLK>` with `KERNEL_ALIGN_MOE_SM90=1`; EP tests + the SM90 kernel's own tests | 4 H100, node-a | 45 min |
| **K1** | EP2 and EP4 vs EP1, `--experts sm90mx`, FFN 3072 | 4 H100, node-a | 30 min |
| **K2** | EP8 vs EP1 over two nodes, `--experts sm90mx` | 2 x 4 H100, exclusive | 30 min |
| **K3** (optional, passed in r1) | EP4 vs EP1 with the reference experts, `--ffn 1024` | 4 H100, node-a | 20 min |

Order: K0 -> K1 -> K3 (single node, any free node), then K2 in a two-node block. Every task
ends by allocation end - 20 min.

## Rules

* Clean tree before and after; GPUs idle at start; install nothing.
* Failures are reported as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-32-ep-results-r2-20261208`. The r1 results
  branch stays as it is.
* Redaction as before: nothing pushed may contain host names, node numbers, job ids, user
  names, absolute paths, PCI ids, GPU UUIDs or the hostname md5 prefix.
  * The `routing_digest_u64` values in the reports are per-owner routing hashes, not
    identifiers: keep them.
* `git commit -s`, no AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print
`eeecece68b30fb8cd57bf2803c6afc00e9505923` (PR #984's head); stop if it does not.

**Environment.** The H100 RL-Kernel environment: torch 2.13.0+cu130, CUDA 13.0, Triton 3.7.1
(same as r1). If it is missing, use any torch 2.13/2.14 + Triton 3.7/3.8 env that builds
`_C`, and say which.

**Compile caches.** Use node-local, run-unique Triton and Inductor caches. A cache on the
shared file system races between ranks and loses `.llir` / `.cubin` files mid-compile. Run
this once per task on every node before its commands; the `export` lines in the blocks below
assume it:

```bash
C=/tmp/k31ep-r2-$(date +%s)-$$; mkdir -p $C/triton $C/inductor
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
```

**NCCL.**
* K0, K1, K3: no NCCL variables.
* K2: the cluster's interface pin plus `NCCL_RUNTIME_CONNECT=0` are allowed.
  * Record the values (interface names only) in `K2/launch_env.txt`.
  * If bootstrap hangs, retry once with `NCCL_P2P_PXN_LEVEL=0` added.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-32-ep-20261206
git worktree add --detach <RLK> eeecece68b30fb8cd57bf2803c6afc00e9505923   # PR #984 head, an ancestor of FETCH_HEAD
git -C <RLK> log -1 --format='%H %s'      # expect eeecece68b30fb8cd57bf2803c6afc00e9505923
git show FETCH_HEAD:h100-handoff/k31-32-ep-20261208-r2/README.md > <OUT>/README-k31-ep-r2.md
```

## K0: build and tests (4 GPUs of node-a)

```bash
cd <RLK>   # TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR exported as above
KERNEL_ALIGN_MOE_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/K0/build.log 2>&1
python -c "import torch, triton; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), _C.__file__, hasattr(_C, 'sm90_moe_bwd_dx'), triton.__version__)" > <OUT>/K0/env.txt
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/models/kimi_k31/test_moe_ep_contract.py tests/distributed/ep/test_k31_moe_ep.py \
  > <OUT>/K0/tests.txt 2>&1
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/test_sm90_fused_moe_mlp.py tests/test_sm90_moe_backward.py > <OUT>/K0/tests-sm90-kernel.txt 2>&1
```

**Expected:**
* `_C.__file__` lies inside `<RLK>`, and `sm90_moe_bwd_dx` is `True`.
* In `tests.txt`, everything passes except `test_sm90mx_experts_fail_closed_off_sm90`, which
  skips on SM90. `test_sm90mx_ep1_layer_is_token_split_invariant` must pass, not skip; it
  failed on `out` in r1.
* `tests-sm90-kernel.txt` is a reference check of the kernel on this build; report its counts
  as they are.

**B200 at this commit:** the two EP test files: 33 passed, 1 skipped (`test_sm90mx_ep1_layer_is_token_split_invariant` skips off SM90). EP2/EP4/EP8 with the reference experts (FFN 3072, 2048 tokens) pass every case, and their out / logp / dx / ids bytes are identical to the run before the shared-row fix: the fix changes only which rows the SM90 kernel groups.

## K1: EP2 and EP4 on node-a

```bash
cd <RLK>   # TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR exported as above
for N in 2 4; do
  PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node $N \
    scripts/check_k31_moe_ep.py --out-dir <OUT>/K1 --experts sm90mx --ffn 3072 --tokens 2048 \
    > <OUT>/K1/ep$N.log 2>&1
done
```

Rank 0 also runs the EP = 1 layer on all 898 experts. It now holds only the MXFP4 weights
(about 15 GB) and no expanded scratch; r1 ran out of memory here. If rank 0 still runs out
of memory, rerun with `--ffn 1536` into `<OUT>/K1-ffn1536` and report the rank and GiB from
the error.

**Expected:** every case in `ep<N>_report.json` has `"pass": true`:
* `vs_ep1` (out, logp, dx, ids, latent_combine_fp32), `run_to_run`, `r3_replay_same_ep` and
  `r3_replay_ep_to_ep1` are all `"equal": true`;
* `trace_vs_ep1.pass` is true;
* `r3_perturbed_replay.detected` is true;
* both `combine_order_controls` have `detected` true. `bytes_changed` is recorded but not
  required, since a 1–2-token batch can be bit-neutral under a reorder.
* All `local_map_controls` and `collective_map_controls` pass.

## K2: EP8 over node-a and node-b

One `torchrun` per node, 4 processes each, with c10d rendezvous on node-a:

```bash
# on node-a and on node-b (same command); NCCL settings as under Rules, recorded in K2/launch_env.txt;
# each node exports its own node-local TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR as above
cd <RLK>
PYTHONPATH=<RLK> NNODES=2 RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --nnodes 2 --nproc-per-node 4 \
  --rdzv-backend c10d --rdzv-endpoint <NODE_A_ADDR>:29533 --rdzv-id k31ep8r2 \
  scripts/check_k31_moe_ep.py --out-dir <OUT>/K2 --experts sm90mx --ffn 3072 --tokens 2048 \
  > <OUT>/K2/ep8-$(hostname -s | md5sum | cut -c1-6).log 2>&1
```

Rank 0 (node-a) writes `<OUT>/K2/ep8_report.json`. **Expected:** as K1. Before pushing,
rename the two logs to `ep8-node-a.log` and `ep8-node-b.log`; the md5 prefix counts as a
host name.

## K3 (optional): reference experts on Hopper

This passed in r1; run it only if time is left.

```bash
cd <RLK>   # TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR exported as above
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  scripts/check_k31_moe_ep.py --out-dir <OUT>/K3 --experts ref --ffn 1024 --tokens 2048 > <OUT>/K3/ep4.log 2>&1
```

## Results

Push `<OUT>` to `handoff/h100-k31-32-ep-results-r2-20261208`: reports, logs, `tests.txt`,
`tests-sm90-kernel.txt` and `env.txt`, but not the `*_tables.pt` files. Include a
`RESULTS.md` table with these columns:
* task, EP, experts, FFN;
* pass;
* the prefill `timing.per_rank[0].wall_ms_median`;
* for anything that did not pass, its first error line, or for a bitwise failure, the first
  `vs_ep1` / `run_to_run` entry with `"equal": false`.
