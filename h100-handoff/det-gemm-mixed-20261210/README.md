# MX: PR #1074, mixed BF16/FP32 operands of the shared FP32 GEMM, on one H100

## Why

PR #1074 (draft, into `test-h3`) fixes the shared FP32 GEMM kernel for a mixed BF16/FP32 operand pair:

- The kernel converts both operands to FP32 and asks for an IEEE dot.
- On B200, Triton 3.7.1 lowers that dot to the TF32 tensor-core MMA when a BF16 load feeds it. That rounds the FP32 operand: 12 mixed cases of `test_shared_fp32_default_index_accuracy_and_invariance` fail on `test-h3`.
- The fix promotes a mixed pair to FP32 on the host before the launch. Same-dtype pairs are passed through unchanged.

On B200, under both Tritons, same-dtype bytes and Triton 3.8.0 bytes are unchanged and the test file passes 38/38. The PR stays a draft until H100 has run the same checks. The bug is expected not to occur on SM90; MX shows whether the fix changes anything there.

## Code

| Worktree | Commit | Branch |
|---|---|---|
| `WH` | `f19d296936b5e7d0307c0a218df6e040a5cb9abf` | fork `fix/det-gemm-fp32-mixed-dtypes` |
| `WB` | `a6298965582952871882221bb149b19055cff9f3` | upstream `test-h3` (the PR's base) |

```bash
git fetch origin fix/det-gemm-fp32-mixed-dtypes
git worktree add --detach <WH> f19d296936b5e7d0307c0a218df6e040a5cb9abf
git worktree add --detach <WB> a6298965582952871882221bb149b19055cff9f3
```

A fresh clone per commit works as well as a worktree; `mx.sh` checks both SHAs and that the trees are clean. If `a62989655` is not in your clone, fetch upstream `test-h3` first.

**Data and build dependencies: none.** No weights, no captures, no earlier results, and nothing is built: the tests and the digest tool use Triton only.

## Environment

| `mx.sh` variable | What | From |
|---|---|---|
| `V` | Diffusers `875373ac` venv: torch 2.13, Triton 3.7.1 | T13-a (`<V>`) |
| `VO` | vLLM-Omni `6039984e` venv: torch 2.14, Triton 3.8.0 | T13-b (`<VO>`) |
| `WH`, `WB` | the two worktrees above | this task |
| `OUT` | `<OUT>/MX` | this task |
| `THIS_DIR` | this folder | this task |
| `GPU` | optional, default 0 | this task |

Install nothing.

## Hardware and time

One H100, any node, pinned with `GPU=<index>` (default 0). B200 dry run: 127 s for all four test runs and digests; expect a few minutes on H100. Ask for `--time=00:30:00` (0.5 GPU-hours at most). **It can share a node** with another job if one GPU is free: it uses that GPU only, a few GB of its memory, and a node-local Triton cache per run under `/tmp`.

## Commands

```bash
export WH=<WH> WB=<WB> OUT=<OUT>/MX THIS_DIR=<this folder> V=<V> VO=<VO> GPU=<index>
mkdir -p $OUT
bash $THIS_DIR/mx.sh 2>&1 | tee $OUT/MX.log
```

## Expected

`summary.json` `"ok": true`, from five gates:

- `head_tests_213`, `head_tests_214`: `tests/ops/gemm/test_det_gemm_fp32.py` passes at the head in both venvs (38 tests).
- `same_dtype_bytes_213`, `same_dtype_bytes_214`: BF16/BF16 and FP32/FP32 outputs equal the base's, 24 of 24.
- `mixed_bytes_214`: under torch 2.14 the mixed-pair outputs equal the base's, 24 of 24.

Reported, not gated:

- the base's test result: on B200 under torch 2.13, 12 failed and 22 passed. On H100 it is expected to pass.
- mixed pairs, head vs base, under torch 2.13. On B200: 0/24 equal, which is the fix. On H100: if the base already computed mixed pairs as FP32, they may be equal.
- the worst error per pair group;
- torch 2.13 vs 2.14 bytes per group;
- the dot instructions in the compiled PTX. On B200 at the base under Triton 3.7.1 these are `tcgen05.mma ... kind::tf32`; on H100 we expect `wgmma` or FMA only.

B200 reference (dry run of this script): `reference/b200/`.

## Sending results back

Push a NEW branch, `handoff/h100-det-gemm-mixed-results-20261210`: start it at this handoff's commit, add `results/MX/`, and push it. Do not add MX to `handoff/h100-h3-image-results-20261123`. Never force-push.

Include every file in `<OUT>/MX`: `MX.log`, `summary.json`, `summary.log`, `exits.txt`, `dirty.txt`, `gpu.txt`, `versions.txt`, `pytest-*.txt`, `digests-*.json`, `digests-*.log` and `ptx-*.txt`.

Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
