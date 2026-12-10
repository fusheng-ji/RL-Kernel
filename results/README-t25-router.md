# H100 handoff: #872 task 25, strict router logits across batch sizes, and the row-invariant candidate (2026-12-10)

Diagnostic for the one failure in the P4 H100 run (`handoff/h100-rfc872-t25-p4-results-20261209`, T0):
`test_layer_rows_do_not_depend_on_the_batch`. One H100, about 15 minutes, any slot.

## Why

RL-Align/RL-Kernel#872 task 25.

The strict MoE router projection must give each token the same FP32 logits whatever batch it is in, because
rollout and training batch the same tokens differently.
- **Current path (D13):** FP32 `torch.mm` under the cuBLASLt contract env. On H100, 16 rows alone and the same
  rows after 1,000 others gave the same experts but different logit bits (router 64 x 8).
- **Why:** cuBLAS picks a kernel per problem size, each summing K in its own order. The earlier evidence covered
  only 2048 x 128 (64 rows vs 4,160).
- **B200, all router shapes:** both cuBLAS paths change logits at every batch size, and the strict gate weights
  then differ on up to 16 of 16 probe rows (no route flips in this sweep).

**Two candidate fixes** (commits `338d0aa94`, `080f0b8c2`; neither is used by the strict layer yet):
- `triton_kahan` (`row_invariant_router_logits`): pinned Triton tiles; K walked in fixed order; IEEE FP32 `tl.dot`
  per chunk, Kahan-compensated.
  - B200: row-invariant at every shape and batch size; more accurate than cuBLASLt (RMS relative error 6e-8 vs
    1e-7 against FP64); faster at 8,192 rows.
  - **But** its bits depend on the Triton version: Triton 3.7.1 and 3.8.0 differ at every shape (each
    row-invariant).
- `mm_lt_chunk1024` (`fixed_shape_cublaslt_router_logits`): cuBLASLt, always on zero-padded 1,024-row chunks, so
  every call runs one kernel.
  - B200: row-invariant at every shape, and the same bits under torch 2.13 and 2.14 (both CUDA 13); RMS error
    4-9e-7; about 2.5x plain `mm` at 4,096 rows.
  - It relies on observed cuBLAS behaviour (one kernel per problem size, per-row results independent of the row's
    place in the tile).

This run answers, on SM90:
1. how large the current path's differences are per router shape and batch size, which kernels it picks, and
   whether gate weights or routes change;
2. whether the candidate is row-invariant and accurate on H100;
3. which candidates give the same bits in the rollout environment (the P4 vLLM env: torch 2.10, CUDA 12.9) and
   the training image (Miles: torch 2.14, CUDA 13.0, Triton 3.8). The strict layer's current path already
   does (P4m M3, 40/40).

**Code:** `<RLK>` = RL-Kernel at this branch's tip (this commit only adds this folder). Nothing is built.

| Stage | Where | What | Cap |
|---|---|---|---|
| **R1** | the P4 vLLM env (torch 2.10), 1 H100 | reproduce the T0 failure; candidate unit tests; probe | 7 min |
| **R2** | the Miles image (torch 2.14), 1 H100 | candidate unit tests; probe, compared with R1 | 7 min |

R2 runs after R1, on the same GPU type. `stage.sh` sets the contract env (`CUBLAS_WORKSPACE_CONFIG=:16:8
CUBLASLT_WORKSPACE_SIZE=1`) itself.

**Gates:**
- `env.txt` of each stage:
  - `HEAD:rl_engine 7706e3d462178eb6a04e19d7a7e77fbf7ae9d67f`, `HEAD:tests 424394e05de7a3fc93f68e8913552ac7d1c58e38`,
    `HEAD:scripts 7e99f643f55452c8f6ee56789d037cd82fbcdc27`, `status []`;
  - the version line names an H100.
- `tests.txt` of each stage: `12 passed`.
- `rowinv.json` of each stage: `summary.<shape>.triton_kahan` and `summary.<shape>.mm_lt_chunk1024` are `true`
  for all five shapes; `rms_rel_err_vs_fp64` is below `2e-7` for `triton_kahan` and below `2e-6` for
  `mm_lt_chunk1024`.
- Recorded, not gated:
  - R1 `repro.txt` (expected: the P4 failure again, `1 failed`);
  - per shape, for `mm_lt` and `mm`: `batches_with_logit_diffs`, per batch `logits_rows_differ`,
    `logits_max_ulp`, `gates_rows_differ`, `routes_rows_differ`, and the `kernels` lists;
  - `ms` per projection;
  - R2 `compare.equal_digests`, per shape, for `triton_kahan` and `mm_lt_chunk1024`.

**What the answers mean:** the strict router needs a candidate that is row-invariant in both stages **and** has
equal R1/R2 digests (rollout and training in different environments).
- `mm_lt_chunk1024` meeting both makes it the drop-in fix: same library as today, a fixed problem size.
- `triton_kahan` meeting only the first, as on B200, means it fits only where rollout and training share one
  image (one Triton build).

## Placeholders

- `<RLK>`: a clean checkout of this branch.
- `<OUT>`: an empty output directory.
- `<PY>`: the Python of the P4 vLLM env (the one `handoff/h100-rfc872-t25-p4-20261209` ran in).
- `<WORK>`: the work directory with `<WORK>/images/miles-inkling2-mini.sqsh` (as for P4m).
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

## Rules

These are the same as for the other handoffs:
- Use a fresh checkout and an idle GPU, and leave the tree clean.
- Install nothing and set no other variables; `stage.sh` sets what it needs.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-router-results-20261210`.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-router-20261210
git worktree add --detach <RLK> FETCH_HEAD
mkdir -p <OUT>
cp <RLK>/h100-handoff/rfc872-t25-router-20261210/README.md <OUT>/README-t25-router.md
```

## R1 (P4 vLLM env)

```bash
srun -p <PART> -A <ACCOUNT> -J exp -N 1 -n 1 --gres=gpu:1 -t 00:15:00 \
  env PATH=$(dirname <PY>):$PATH bash <RLK>/h100-handoff/rfc872-t25-router-20261210/stage.sh <RLK> <OUT> R1
```

## R2 (Miles image)

```bash
srun -p <PART> -A <ACCOUNT> -J exp -N 1 -n 1 --gres=gpu:1 -t 00:15:00 \
  --container-image=<WORK>/images/miles-inkling2-mini.sqsh --container-remap-root --no-container-mount-home \
  --container-writable --container-mounts=<RLK>:<RLK>,<OUT>:<OUT> --container-workdir=/root \
  bash <RLK>/h100-handoff/rfc872-t25-router-20261210/stage.sh <RLK> <OUT> R2 <OUT>/R1/rowinv.json
```

**Expected:** each stage prints `repro exit=1` (R1; R2 records its own), `tests exit=0`,
`probe exit=0`.

## Results

Push `<OUT>` to `handoff/h100-rfc872-t25-router-results-20261210` with a `RESULTS.md` that gives:
- both `env.txt` version lines and test counts;
- per stage, the `summary` table (shape x projection);
- for `mm_lt`, per shape: the batch sizes with differences, the max `logits_max_ulp` and `gates_rows_differ`, any
  `routes_rows_differ`, and the kernel names alone (`alone_kernels`) and for batch 1 / 16 / 1000 / 4096;
- `rms_rel_err_vs_fp64` and `ms` per projection and shape;
- R2 `compare`.
