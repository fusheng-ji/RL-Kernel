# H100 handoff: #872 task 25, the strict router fix (fixed-chunk cuBLASLt, D13 revised) (2026-12-10)

Confirms the router fix in the rollout env and the training image. One H100, about 25 minutes (two stages, one after
the other), any slot. Nothing is built.

## Why

RL-Align/RL-Kernel#872 task 25.

The strict MoE router's FP32 `torch.mm` is not row-invariant: cuBLAS picks a kernel per batch size. In the P4 run's
T0, and at every router shape in the router run (`handoff/h100-rfc872-t25-router-results-20261210`), a token's logits
and gate weights changed with its batch.

**The fix** (commit `70e6f4bc6`): `strict_router_logits` is the one router for the vLLM binding, the Megatron
binding and `strict_moe_forward`. It now runs `fixed_shape_cublaslt_router_logits`: FP32 cuBLASLt on zero-padded
1,024-row chunks. Every call then has one problem size and runs one kernel.
- **Router run (H100):** row-invariant at 5 shapes x 18 batch sizes in both environments, with the same bits in
  both.
- **Ids:** backend `rlkernel.router_projection.cublaslt_fixed_chunk_fp32.v1`, router_contract
  `sm90_cublaslt_fixed_chunk`.
- **Contract checks unchanged:** SM90, TF32 off, and the cuBLASLt process env. Backward keeps the old FP32 `mm`
  gradients.
- **Compile and CUDA graphs:** the router is excluded from `torch.compile`, and a CUDA-graph capture with another
  chunk size is refused.
- **Branch:** this branch also carries the Miles R3 binding (`75970f020`), which has not run on H100 before.

This run answers, on SM90:
1. **T0:** do the strict-layer and router tests pass in both environments?
   - the layer test, at batches not divisible by 1,024 and across a chunk boundary (it fails today);
   - the router at 64x8, 2048x128 and 7168x256 across batch sizes;
   - CUDA-graph replay and `torch.compile` give eager's bits;
   - gradients equal the `mm` path's.
2. **P1 and P2 (vLLM env):**
   - P1: do the engine's calls equal `strict_moe_forward` recomputes on the captured inputs?
   - P2 (`torch.compile` + CUDA graphs): is the strict layer bound, does it generate, and how many prompts' tokens
     equal P1's?
3. **M1 (Miles image):** does the real Megatron `MoELayer` pass all checks, and the Miles R3 checks? Does M2
   (no contract env) refuse?
4. **D:** do the rollout env and the training image give the strict layer the same bits?

| Stage | Where | What | Cap |
|---|---|---|---|
| **H1** | the P4 vLLM env (torch 2.10), 1 H100, in `<RLK1>` | T0; D; P1; P2 | 15 min |
| **H2** | the Miles image (torch 2.14), 1 H100, in `<RLK2>` | T0 (+ Megatron and Miles tests); D compared with H1; M1; M2 | 12 min |

`stage.sh` sets the contract env (`CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`) itself; only M2 runs
without it.

**Gates:**
- `env.txt` of each stage:
  - `HEAD:rl_engine c3056b0141ec332e0b17fc51e4274eba0b686942`, `HEAD:tests f13d31cb36617a0dc31c041f8608a77ffd85720a`,
    `HEAD:scripts c7dedb586764e241e39c815d2d262e6aff1dc0df`;
  - `status []` and `status after []`;
  - the version line names an H100. H1 has a `vllm` line; H2 has `megatron` and `miles replay_base` lines.
- `tests.txt`: H1 `47 passed`; H2 `84 passed, 1 skipped`, where the skip is the vLLM patch test. None is skipped
  for "router contract is SM90". The B200 dry run had 43 + 4 and 80 + 5, with those 4 layer tests skipped.
- `exits.txt`: `T0 exit=0` and `D exit=0`; H1 `P1 exit=0` and `P2 exit=0`; H2 `M1 exit=0` and `M2 exit=1`.
- H1 `p1-eager.json`:
  - `"pass": true`;
  - every layer in `training_recompute` has `bitwise: true`;
  - `provenance.router_contract` is `sm90_cublaslt_fixed_chunk`.
- H2 `m1-megatron.json`:
  - `"pass": true`;
  - every check is `true` for both expert classes, and in `miles` for both;
  - `provenance.router_contract` is `sm90_cublaslt_fixed_chunk`.
- H2 `m2-no-contract.log` names `CUBLAS_WORKSPACE_CONFIG`.
- H2 `digest.json` `compare`: equal at all five token counts (`differs` empty).

**Recorded, not gated:**
- H1 P2: `bound_ok`, `generated_ok`, and the number of prompts whose tokens equal P1's. P4 had 2 of 4; compile
  changes other ops too.
- M1 `native` (route agreement with Megatron's own router).
- The `ms` lines, if any.

**What the answers mean:**
- **All gates pass:** the fixed-chunk router fixes D13a on SM90 in both environments and keeps rollout and training
  on the same bits. Task 25 can go on with this router.
- **T0's row-invariance tests fail on H100:** the router fix doesn't hold, despite the router run. Stop. The
  fallback is RL-Kernel's FP32 row-wise kernel, which needs Wenbo's decision.
- **D differs:** the two environments' cuBLAS builds disagree at the strict layer's shapes. Check which token
  counts differ.

## Placeholders

- `<RLK1>`, `<RLK2>`: two clean checkouts of this branch, one per stage.
- `<OUT>`: an empty output directory.
- `<PY>`: the Python of the P4 vLLM env (the one `handoff/h100-rfc872-t25-p4-20261209` ran in).
- `<WORK>`: the work directory with `<WORK>/images/miles-inkling2-mini.sqsh` (as for P4m).
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

## Rules

These are the same as for the other handoffs:
- Use fresh checkouts and an idle GPU, and leave the trees clean.
- Install nothing and set no other variables; `stage.sh` sets what it needs.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-router-fix-results-20261210`, with no model directory.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-router-fix-20261210
git worktree add --detach <RLK1> FETCH_HEAD
git worktree add --detach <RLK2> FETCH_HEAD
mkdir -p <OUT>
cp <RLK1>/h100-handoff/rfc872-t25-router-fix-20261210/README.md <OUT>/README-t25-router-fix.md
```

## H1 (P4 vLLM env)

```bash
srun -p <PART> -A <ACCOUNT> -J exp -N 1 -n 1 --gres=gpu:1 -t 00:15:00 \
  env PATH=$(dirname <PY>):$PATH bash <RLK1>/h100-handoff/rfc872-t25-router-fix-20261210/stage.sh <RLK1> <OUT> H1
```

## H2 (Miles image, after H1)

```bash
srun -p <PART> -A <ACCOUNT> -J exp -N 1 -n 1 --gres=gpu:1 -t 00:12:00 \
  --container-image=<WORK>/images/miles-inkling2-mini.sqsh --container-remap-root --no-container-mount-home \
  --container-writable --container-mounts=<REPO>:<REPO>,<RLK2>:<RLK2>,<OUT>:<OUT> --container-workdir=/root \
  bash <RLK2>/h100-handoff/rfc872-t25-router-fix-20261210/stage.sh <RLK2> <OUT> H2 <OUT>/H1
```

`<REPO>` is mounted so that git can reach the worktree's metadata inside the container. P4m's first attempt lost its
identity lines without it.

**Expected:**
- H1 prints `T0 exit=0`, `D exit=0`, `P1 exit=0` and `P2 exit=0`.
- H2 prints `T0 exit=0`, `D exit=0`, `M1 exit=0` and `M2 exit=1`.

## Results

Push `<OUT>` to `handoff/h100-rfc872-t25-router-fix-results-20261210` with a `RESULTS.md` that gives:
- both `env.txt` and both `exits.txt` files;
- test counts and the `-rs` skip lists;
- H1 P1: `pass`, and per layer `calls` and `bitwise`; `provenance`;
- H1 P2: `bound_ok`, `generated_ok`, and how many prompts' tokens equal P1's;
- H2 M1: `pass`, the checks per expert class, `miles`, `native`, and `provenance`;
- H2 M2: the error line;
- H2 `digest.json` `compare`.
