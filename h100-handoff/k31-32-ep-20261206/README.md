# H100 handoff: Kimi-K3.1 expert parallelism with the SM90 MXFP4 expert kernel (2026-12-06)

## Why

RFC RL-Align/RL-Kernel#924 item 32 (`ep4_ep8_ep16_ep32`): one K3.1 latent-MoE layer (896 routed experts, top-16,
2 shared experts) over a real NCCL expert-parallel group. Rank `r` owns experts `[r * 896 / R, (r + 1) * 896 / R)`,
rows travel by `all_to_all_single` in (expert, global token, slot) order and come back to the token's home rank,
which combines them in FP32 in slot order. The EP = R outputs, selected-token logprobs, input gradients and
selected ids must equal the EP = 1 run byte for byte, and the per-rank traces must equal the EP = 1 routing.

On B200 this runs with a batch-invariant reference expert MLP (the strict MXFP4 expert kernel of the repo,
`Sm90FusedMoeMlp`, is SM90 only). This handoff runs the same check with that SM90 kernel as the expert MLP
(`--experts sm90mx`): the repo's MXFP8 x MXFP4 WGMMA forward and BF16 WGMMA backward on the same synthesized
MXFP4 weights. Its activation is DSv4 clamp-SwiGLU, not K3.1 SiTU-GLU, so this qualifies the EP path over the
existing strict MXFP4 kernel family; it is not the item-22 kernel.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (feature branch `feat/k31-32-ep`; contains local
merges of the open K3.1 PRs it builds on). **Scripts:** `scripts/check_k31_moe_ep.py` and the two test files below,
nothing else.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **K0** | build `<RLK>` with `KERNEL_ALIGN_MOE_SM90=1`; the EP test files | 4 H100, node-a | 25 min |
| **K1** | EP2 and EP4 vs EP1, `--experts sm90mx`, real FFN 3072 | 4 H100, node-a | 15 min |
| **K2** | EP8 vs EP1 over two nodes, `--experts sm90mx` | 2 x 4 H100, exclusive | 15 min |
| **K3** (optional) | EP4 vs EP1 with the K3.1 reference experts (`--experts ref --ffn 1024`) | 4 H100, node-a | 10 min |

Order: K0 -> K1 -> K2 -> K3. K1 and K3 need only node-a; K2 needs both nodes.

## Rules

Same as the other handoffs: clean tree before and after, GPUs idle at start, no NCCL variables, install nothing,
failures reported as they are (keep the log, change nothing), push only the results branch
`handoff/h100-k31-32-ep-results-20261206`, redaction as before (no host names, node numbers, job ids, user names,
absolute paths, PCI ids or GPU UUIDs in anything pushed), `git commit -s`, no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-32-ep-20261206
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/k31-32-ep-20261206/README.md > <OUT>/README-k31-ep.md
```

## K0: build and tests (4 GPUs of node-a)

```bash
cd <RLK>
KERNEL_ALIGN_MOE_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/K0/build.log 2>&1
python -c "import torch; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), _C.__file__, hasattr(_C, 'sm90_moe_bwd_dx'))" > <OUT>/K0/env.txt
PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/models/kimi_k31/test_moe_ep_contract.py tests/distributed/ep/test_k31_moe_ep.py > <OUT>/K0/tests.txt 2>&1
```

**Expected:** `_C.__file__` inside `<RLK>` and `True` for `sm90_moe_bwd_dx`. Every test passes except
`test_sm90mx_experts_fail_closed_off_sm90`, which skips on SM90; `test_sm90mx_ep1_layer_is_token_split_invariant`
must pass (not skip) and `test_nccl_ep_matches_ep1` runs on 4 GPUs. **B200 (2026-12-06, this commit):** 31 passed, 1 skipped
(`test_sm90mx_ep1_layer_is_token_split_invariant` skips off SM90; `test_sm90mx_experts_fail_closed_off_sm90` runs).

## K1: EP2 and EP4 on node-a

```bash
cd <RLK>
for N in 2 4; do
  PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node $N \
    scripts/check_k31_moe_ep.py --out-dir <OUT>/K1 --experts sm90mx --ffn 3072 --tokens 2048 \
    > <OUT>/K1/ep$N.log 2>&1
done
```

Rank 0 also runs the EP1 layer with all 898 experts (MXFP4 weights about 16 GB plus the kernel's E4M3 expansion,
about 30 GB). If rank 0 runs out of memory, rerun with `--ffn 1536` into `<OUT>/K1-ffn1536` and say so.

**Expected:** each `ep<N>_report.json` has `"pass": true`; in every case `vs_ep1` (out, logp, dx, ids,
latent_combine_fp32), `run_to_run`, `r3_replay_same_ep`, `r3_replay_ep_to_ep1` all `"equal": true`,
`trace_vs_ep1.pass` true, `r3_perturbed_replay.detected` true, both `combine_order_controls` `detected` true
(`bytes_changed` is recorded, not required: a 1-2 token batch can be bit-neutral under a reorder); all `local_map_controls` and `collective_map_controls` pass.

## K2: EP8 over node-a and node-b

One `torchrun` per node, 4 processes each, c10d rendezvous on node-a:

```bash
# on node-a and on node-b (same command):
cd <RLK>
PYTHONPATH=<RLK> NNODES=2 RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --nnodes 2 --nproc-per-node 4 \
  --rdzv-backend c10d --rdzv-endpoint <NODE_A_ADDR>:29533 --rdzv-id k31ep8 \
  scripts/check_k31_moe_ep.py --out-dir <OUT>/K2 --experts sm90mx --ffn 3072 --tokens 2048 \
  > <OUT>/K2/ep8-$(hostname -s | md5sum | cut -c1-6).log 2>&1
```

Rank 0 (node-a) writes `<OUT>/K2/ep8_report.json`. **Expected:** as K1. Before pushing, rename the two logs to
`ep8-node-a.log` / `ep8-node-b.log` (the md5 prefix is a host name).

## K3 (optional): the K3.1 reference experts on Hopper

```bash
PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) torchrun --standalone --nproc-per-node 4 \
  scripts/check_k31_moe_ep.py --out-dir <OUT>/K3 --experts ref --ffn 1024 --tokens 2048 > <OUT>/K3/ep4.log 2>&1
```

(The reference experts keep BF16 weights and their transposes: FFN 3072 needs about 118 GB on rank 0 and does not
fit; FFN 1024 needs about 40 GB.) **Expected:** as K1.

## Results

Push `<OUT>` (reports, logs, `tests.txt`, `env.txt`; not the `*_tables.pt` files) to
`handoff/h100-k31-32-ep-results-20261206`, with a `RESULTS.md` table: task, EP, experts, FFN, pass, the prefill
`timing.per_rank[0].wall_ms_median`, anything that did not pass and its first error line.
