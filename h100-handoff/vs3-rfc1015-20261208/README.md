# H100 handoff: Vidu S3 strict operators, streaming replay and TP/EP (RFC #1015), 2026-12-08

> **Round 2** (branch `handoff/h100-vs3-rfc1015-r2-20261208`) reruns S2 only: follow
> `README-r2.md`, not this file. This file describes round 1, run at `f43e3ff7e`. Since then the
> scripts changed in three ways: `stage.sh` checks only the stage's own `GPUS=`, `collect.py`
> masks torchrun's host lines, and `check.py`'s S2 message is fixed.

## Why

RFC RL-Align/RL-Kernel#1015 brings Vidu S3 in as a train/rollout consistency target. This
handoff covers the rows claimed in that RFC: 09, 10, 11-14, 15, 16, 17, 18, 19, 20, 26 and
34-36. All of them pass on B200. This handoff was dry-run on B200 nodes limited to 4 GPUs each, with the
same scripts and stages; every stage passed (summary in `reference/b200-reference.json`). No PR is open
yet; the H100 results go into each PR body.

H100 bits are their own qualification. Every gate compares against a reference computed in the
same run on the same GPU (the PyTorch golden, TP1, the non-streaming replay). Never compare H100
digests with B200 digests. The B200 reference is there only for coverage: the same number of
checks and cells must run.

What the H100 run answers, per package:

| Rows | Code | Why H100 |
|---|---|---|
| 10, 09 | Triton + libdevice RoPE tables, fused Q/K RMSNorm + RoPE | No tensor cores, no SM-specific path. Confirms the Triton/ptxas build for sm_90a gives the golden bits too |
| 15, 16, 17, 26 | AdaLN tables, sandwich RMSNorm, exact-erf GELU / SwiGLU MLP, flow step | Row 17 `gemm="tc"` runs `wgmma` on SM90 (`tcgen05` on SM100). Invariance and determinism must hold with wgmma. Eager forward kernels are picked per device, so the batch-invariance sweep (reported) is new data |
| 11-14 | Joint attention (FA4), chunk KV cache, streaming rollout == windowed replay | FA4 runs `flash_fwd_sm90` / `flash_bwd_sm90`. Row 14 is the core gate: max abs diff 0 between rollout and replay |
| 18, 19, 20 | Router, route plan + slot combine, grouped GELU GEMM | **Row 20 has an SM90-only configuration** (8 warps, gather through `index_select` instead of TMA gather, no warp specialisation). It has never run: this is the first execution |
| 34, 35, 36 | Strict TP block, router-logit all-reduce, EP vs TP-sliced experts with gradients | 4-GPU nodes: TP/EP 1/2/4 inside a node, TP8/EP8 across two nodes. Collectives are byte-only NCCL `all_gather` / `all_to_all` |

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit. It is a merge of five
package branches on one base (upstream `main` plus the Vidu S3 base: config, loader, golden
block). Nothing in it is upstream yet.

**Scripts:** use only `h100-handoff/vs3-rfc1015-20261208/scripts/{stage.sh, check.py, collect.py}`.
They call the gate scripts under `benchmarks/vidu_s3/` and
`benchmarks/distributed/vidu_s3_ws2_matrix.py`.

**Environment:** the H100 RL-Kernel env (torch 2.13.0+cu130, Triton 3.7.1), the one item 31's and
item 35's H100 runs used, with `python`, `torchrun` and `ninja` on `PATH`. No Vidu weights and no
upstream Vidu checkout are needed: every gate runs on synthetic fixtures with the released
geometry. Do not pass `--weights`, `--checkpoint` or `--upstream`.

Rows 11-14 need the FA4 CuTe kernels from vLLM 0.30.0. S0 prints `fa4 True|False` in `env.txt`.
If it is `False`, run every stage anyway and report it. Do not install anything.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `_C` for sm_90, env check, `tests/models/vidu_s3` | 1 H100 | 30 min |
| **S1** | 12 single-GPU row gates | 1 H100 | 60 min |
| **S2** | WS2 matrix on one node: TP 1/2/4, EP 1/2/4, layers 0 + 1, strict vs golden and vs autograd | 4 H100, node-a | 40 min |
| **S3** | WS2 matrix across two nodes: TP8 and EP8 span both nodes, strided TP2/TP4 groups | 2 x 4 H100, exclusive | 40 min |

Order: S0 -> S1 -> S2 -> S3. S2 takes all 4 GPUs of a node, so on one 4-GPU node S1 and S2 run one
after the other (minutes each). S1 may instead run on the other node while S2 runs: `stage.sh`
checks only the GPUs it is given in `GPUS=` (nvidia-smi indices) and runs on exactly those. If a
stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun with other
settings.

## Rules

Same as the other handoffs:

- Clean tree before and after (`stage.sh` records both). GPUs idle at start. Install nothing.
- No NCCL variables in S0-S2. In S3 only the interface pin (`NCCL_SOCKET_IFNAME`,
  `GLOO_SOCKET_IFNAME`, set by `stage.sh` from `IFACE`) and `NCCL_RUNTIME_CONNECT=0`.
- Triton and Inductor caches are node-local and unique per run. `stage.sh` creates them under
  `$VS3_LOCAL_TMP` (default `/tmp`) and removes them afterwards.
- Report failures as they are: keep the log, change nothing.
- Push only the results branch `handoff/h100-vs3-rfc1015-results-20261208`.
- Redaction as before. Nothing pushed may contain host names, node numbers, job ids, user names,
  numeric UIDs/GIDs, absolute paths, PCI ids or GPU UUIDs. `collect.py` rewrites paths and refuses
  files that still hold a private value.
- Commit with `git commit -s`. No AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-vs3-rfc1015-20261208
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -2 --format='%H %s'
```

The second line printed must be the merge `Merge branch 'vs3/ws2' into vs3/h100`. The handoff
directory sits in `<RLK>` itself (it only adds files under `h100-handoff/`), so the checkout is
`FETCH_HEAD`, not its parent.

Every stage takes the same three variables: `RLK=<RLK>`, `OUT=<OUT>` (a results directory outside
`<RLK>`) and `TAG` (a fresh name per attempt, e.g. `r1`). A stage refuses to reuse a run directory
(exit 4) and refuses its `GPUS=` when one of them is busy, missing, or the count does not match
the stage (exit 96, not a result: rerun with a new `TAG` once they are free). Other GPUs of the
node may be in use.

## S0: build, env check and tests (1 H100)

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 GPUS=0 bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s0
```

`setup.py` targets the visible GPU, so this must run on the H100 node, with ninja on `PATH`
(serial builds take ~15 min). No `KERNEL_ALIGN_*` variable is needed: no Vidu S3 path uses the
`_C` det_gemm.

**Gate S0** (`<OUT>/s0-r1/verdict.txt` ends `STAGE s0 PASS`):

- `build rc=0`; `env.txt` shows `ext True in_tree True`, torch 2.13.0+cu130, Triton 3.7.1, cc 9.0.
- `pytest.log`: 0 failed. B200: 223 passed, 4 skipped (the 4 skips need the Vidu weights).
  B200 took 2 min 43 s for the tests and about 1 min for the build with ninja.
- `fa4` is reported, not gated.

If S0 fails, stop and report. S1-S3 use its build.

## S1: single-GPU row gates (1 H100)

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 GPUS=0 bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s1
```

Runs, in this order, each with `--out <name>.json`:

| Name | Script (`benchmarks/vidu_s3/`) | Verdict key |
|---|---|---|
| row10 | `rope_phase_tables_gate.py` | `all_pass` |
| row09 | `qk_rmsnorm_rope_identity_gate.py` | `all_pass` |
| row15 | `row15_adaln_gate.py` | `pass` |
| row16 | `row16_sandwich_norm_gate.py` | `pass` |
| row17 | `row17_dense_mlp_gate.py` | `pass` |
| row26 | `row26_flow_step_gate.py` | `pass` |
| row18 | `row18_gate.py` | `pass` |
| row19 | `row19_gate.py` | `pass` |
| row20 | `row20_gate.py` | `pass` |
| row11_12 | `joint_attention_gate.py` | `pass` |
| row13 | `block_causal_kv_cache_gate.py` | `pass` |
| row14 | `streaming_replay_gate.py` | `pass` |

**Gate S1:** every line of `verdict.txt` reads `PASS`, and no line says `coverage ... FINDING`.
The B200 coverage per gate is in `reference/b200-reference.json` (s1). Rows 09 and 10 run fewer
checks here than in their PR bodies (58 and 204) because the comparison with the upstream code
needs `--upstream`, which this handoff does not use. On B200 the whole stage took 3.5 min (row 14,
the longest, 51 s).
A coverage finding means a check or arm was skipped or added on H100: report it with the JSON.
A gate that fails keeps running the others; report each failing JSON's first failing check
(`checks[*]` with a false `pass` / `equal`).

Reported, not gated, but please keep in the JSON: row 17 `tc` and `ieee` digests, row 16/17
`eager_prior_art.batch_invariance_sweep.*`, row 20 timings and row 11/12 `accuracy_latency`.

## S2: WS2 matrix on one node (4 H100 of node-a)

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 GPUS=0,1,2,3 bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s2
```

This is `torchrun --standalone --nproc-per-node 4 benchmarks/distributed/vidu_s3_ws2_matrix.py
--layers 0,1 --tp 1,2,4 --ep 1,2,4 --golden`. Each rank compares its slice of every output (and,
for the MoE layer, every gradient) against a TP1 run it computes itself.

**Gate S2:** `run.log` ends `gated_pass=True` and `verdict.txt` reads `STAGE s2 PASS`, with the
same number of gated cells as the B200 reference (24 on a 4-GPU node; about 1 min on B200). That covers, on layer 0 (dense) and layer 1
(MoE):

- block TP1 rerun, TP2, TP4 (video, audio, caption, current KV, caption KV, reference tokens and
  reference KV, plus a rerun with cached reference KV);
- block with EP MoE at TP/EP 2 and 4, router TP 1/2/4 (FP32 logits, indices, weights);
- MoE forward EP 1/2/4;
- MoE gradients (out, x, fc1, fc2, proj, gate) TP1 rerun, TP 2/4, EP 1/2/4.

Reported, not gated: `released-row-tp{n}` (the released BF16-partial recipe; on B200 37-59 % of
outputs change), `strict-tp1-vs-golden`, `strict-grad-vs-autograd` (B200 relative L2 error
1.7e-3 to 3.4e-3).

## S3: WS2 matrix across two nodes (2 x 4 H100, exclusive)

Run once per node, at the same time, with node-a as `NODE_RANK=0`:

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<NODE_A> MASTER_PORT=<PORT> IFACE=<IFACE> \
  bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s3
```

`<RLK>` and `<OUT>` must be on a file system both nodes see. Global rank 0 writes
`<OUT>/s3-r1/node0/ws2.json`; node 1's `verdict.txt` only says so.

**Gate S3:** node 0's `verdict.txt` reads `STAGE s3 PASS` with the B200 cell count (46 on
2 x 4 B200; about 1 min). On top of S2's
cells, this adds TP8 and EP8 (groups span both nodes), `-xnode` cells (TP2/TP4 groups with one
rank per node), and gradients across nodes.

## Return

```bash
cd <RLK>
for s in s0-r1 s1-r1 s2-r1 s3-r1/node0 s3-r1/node1; do
  RLK=<RLK> OUT=<OUT> python h100-handoff/vs3-rfc1015-20261208/scripts/collect.py <OUT>/$s <RESULTS>/results/$s
done
```

Push `<RESULTS>` to `handoff/h100-vs3-rfc1015-results-20261208`, with `results/README.md` holding
the four `verdict.txt` files, start/end times, exit codes, and the GPU model and driver. Keep every
JSON. If `collect.py` refuses a file, fix the leak by hand (replace the value) and say so; never
push the `.private` file.
