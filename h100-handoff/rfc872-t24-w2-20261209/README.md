# RFC #872 task 24 on H100, W2: strict GEMM, RoPE and linear logp at Qwen3-32B shapes (SM90 unit checks)

Round 1 (`handoff/h100-rfc872-t24-dense32b-20261208`, results `9d9ce0407` and `cbdf56fc1`) covered the FFN fusion kernels, the paged decode at GQA ratio 8 and the TP arena. This package covers the rest of the task 24 SM90 shape list: for each kernel, the rows the rollout computes (decode token, small batch, prefill chunk) must be bitwise equal to the same rows inside the training batch. Qwen3-8B TP4 shapes run next to the Qwen3-32B ones as controls. These are unit tests on one GPU: no model, no AReaL, no checkpoint.

## Branches

| branch | base | content |
|---|---|---|
| `handoff/h100-rfc872-t24-w2-20261209` (this one) | `e11819bd9` (round 1 handoff, on RL-Align/RL-Kernel#985 head `799e2b9c7`) | this directory + one new test file, `tests/backends/cuda/test_strict_32b_shapes_sm90.py` |
| `handoff/h100-rfc872-t24-w2-results-20261209` | the tip of this branch | expected back: `h100-handoff/rfc872-t24-w2-20261209/results/`, fast-forward only |

## Stages

One H100 (GPU 0) of a 1 × 4 or 2 × 4 allocation; nothing else is used. `t24_run.sh` runs all stages in one `srun` step on the job's first node. Each stage has its own cap; a failed stage does not stop the next. All stages run with `CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1` (the strict runtime's cuBLASLt startup contract).

| stage | what | GPUs | cap | gate |
|---|---|---:|---:|---|
| S0 | tree check (contains `799e2b9c7`, clean), SM90 check, `rl_engine._C` built in this tree with `KERNEL_ALIGN_DET_GEMM_SM90=1 KERNEL_ALIGN_FORCE_SM90=1`, `_C` loaded from this tree, and `det_gemm_sm90_compiled()`, `rope_apply_sm90`, `fused_linear_logp_sm90` all present (in `build/build-check.txt`) | 1 | 30 min | `S0 OK` in `status.txt` |
| W1 | `DetGemmOp.linear`, both strict backends (`cublaslt_nosplitk`, `sm90`): rollout rows 1 / 4 / 64 / 513 vs the same rows in a 2,048-row training batch. Weights per rank at TP4: 8B q/k/v (1,536 × 4,096), o (4,096 × 1,024), gate/up (6,144 × 4,096), down (4,096 × 3,072); 32B q/k/v (2,560 × 5,120), o (5,120 × 2,048), gate/up (12,800 × 5,120), down (5,120 × 6,400). 64 cases | 1 | 20 min | 8B all pass, then 32B all pass = PASS |
| W2 | `RoPESM90Op`, 1 / 2 / 8 / 16 heads per rank (8B TP4 8 / 2, 32B TP4 16 / 2, 32B TP8 8 / 1), sequence 513 / 4,097: decode token, 256-token prefill chunk and one sequence of a batch of 4 vs the training sequence. 24 cases | 1 | 15 min | 2- and 8-head controls pass, then 1 and 16 heads pass = PASS |
| W3 | `sm90_deterministic_linear_logp`, hidden 4,096 (8B control) and 5,120 (32B), vocab 37,984 (TP4 shard) and 151,936 (full): rollout entry (`return_logits=True`, rows 1 / 4 / 64) vs training entry (1,024 rows); logp and LSE. 12 cases | 1 | 20 min | hidden 4,096 passes, then 5,120 passes = PASS |

Gate wording in `SUMMARY.txt`: `PASS`; `FAIL (32B gap: control green)` = the shape breaks batch invariance; `INCONCLUSIVE (8B control did not all pass)` = the environment or the setup, not the 32B shape.

Expected time: build ~2.5 min with `ninja` on PATH (15 min without), W1–W3 under 5 min together. **Total about 10 min with ninja, 25 min without. Ask for a 30 min slot; cap 1 h.** If time is short, run `T24_STAGES=W1` (the GEMMs carry most of the risk).

## Step 0: prepare (login node, no GPU)

1. Check out this branch on the shared filesystem (a fresh clone or worktree, never a tree installed with `pip install -e`):
   ```bash
   git clone -b handoff/h100-rfc872-t24-w2-20261209 https://github.com/fusheng-ji/RL-Kernel.git "$T24_OUT/tree"
   ```
2. Set, and keep for the whole run: `AREAL_BUNDLE` and `T24_BUNDLE_SCRIPTS` (the bundle of the task 22 A/B and of round 1; `T24_BUNDLE_SCRIPTS` is the directory holding its `cluster_env.sh`), and `T24_OUT`, a new output root on the shared filesystem (not under the home quota).
3. The bundle must provide `pytest` (round 1 used it). Put `ninja` on PATH if the bundle has none.

## Step 1: run (in the allocation)

```bash
cd "$T24_OUT/tree/h100-handoff/rfc872-t24-w2-20261209"
bash t24_run.sh <JOB>              # all stages; T24_STAGES=W1 for W1 only
cat "$T24_OUT/status.txt" "$T24_OUT/SUMMARY.txt"
```

The build runs on the H100 node: `setup.py` compiles only for the visible GPU architecture.

## Step 2: results (expected back)

```bash
bash t24_collect.sh            # copies into ./results/, redacts, checks the XML, prints REDACTION OK
git switch -c handoff/h100-rfc872-t24-w2-results-20261209
git add results && git commit -s -m "results: RFC #872 task 24 W2 SM90 checks at Qwen3-32B shapes"
```

`results/` holds: `status.txt`, `SUMMARY.txt` (per stage and per shape group, gates), `build/build-check.txt` (tree, GPU, torch/CUDA, `_C` sha256, SM90 entry points), `build/build-tail.log`, and `stages/<stage>.{log,xml,env}` (pytest output, JUnit, and the variables the stage added). `t24_collect.sh` replaces user, group, host, home, tree, bundle and output paths, IPs and GPU UUIDs with placeholders (`<USER>`, `<GROUP>`, `node-a`, `<HOME>`, `<WORK>`, `<TREE>`, `<BUNDLE>`, `<T24_OUT>`, `<IP>`, `<GPU-UUID>`; written `&lt;…&gt;` in the `.xml` files so they stay valid XML), checks that each `.xml` parses, and stops if any path remains. Check once more by eye before pushing; no job ids, no node names. Commit with `git commit -s`, without AI attribution. Push fast-forward only, never force.

## Pitfalls

- The build needs both flags: `KERNEL_ALIGN_DET_GEMM_SM90=1` compiles the det_gemm TMA kernels (without it W1's `sm90` cases raise "built without KERNEL_ALIGN_DET_GEMM_SM90=1; refusing naive fallback"), `KERNEL_ALIGN_FORCE_SM90=1` compiles the SM90 RoPE and fused linear logp; neither implies the other. `t24_run.sh` sets both and S0 stops if any of the three entry points is missing.
- If S0 reports `_C not loaded from this tree`, an editable install shadows this tree: unset `PYTHONPATH` additions from the bundle, or run from a fresh shell.
- `CUDA_HOME` exported by the shell can pick the wrong toolkit for the build; `t24_run.sh` unsets it before sourcing the bundle.
- W1's `cublaslt_nosplitk` cases fail closed with `requires CUBLAS_WORKSPACE_CONFIG=:16:8` if the stage started without the variables; `stages/W1-gemm.env` shows what the stage set.
- The test file is new here (written on B200, where these kernels cannot run; its mechanics were checked with torch stand-ins). If a stage errors on an API detail rather than failing a comparison, report the log; the stages are independent.
