# H100 handoff, round 2: Hy4.1-flash 17a, 17b, 17c, 1 H100 (2026-12-25)

RFC RL-Align/RL-Kernel#1408, row 17. H100 has not run any of this code.

**This replaces `handoff/h100-hy41-17abc-20261225`. Do not run that one:** its 17a is a Triton kernel that has since
been replaced by `torch.mm`.

| Slice | What | Files |
|---|---|---|
| 17a | latent projections 3072 ↔ 1536, with the shared expert merged into the up-projection | `rl_engine/kernels/ops/cuda/moe/hy41_latent_proj.py` (`torch.mm`, cuBLAS) |
| 17b, 17c | Top-16 route plan, slot-ordered FP32 combine, backward | `rl_engine/kernels/ops/cuda/moe/hy41_route_plan.py`, `csrc/cuda/moe/k31_moe_combine.cu` |

Code: `68eb304e62f3c6854515c66efdb0e7cbedf0d977`. This branch adds only this folder on top of it.

## The question for H100

Does cuBLAS keep a row's bytes at every batch size? **On B200 it does**, at every size from 1 to 1100 and at six sizes
up to 4000. **On H100 it is unknown**: cuBLAS uses other kernels there and promises nothing.

If it does not, that is a useful result, not a broken run. H100 then needs another kernel for 17a, and
`fallback_probe.txt` tells whether our former Triton kernel can be that one. Change nothing, and return the logs.

## Run

One H100, 8 or more CPU cores, 64 GB of memory. Estimated 15 to 30 minutes, most of it the build. **Time cap: 1 hour.**
Stop at the cap and return what exists.

Environment: torch 2.13 with CUDA 13, Triton 3.7.1, a CUDA toolkit with `nvcc`, and `ninja` on `PATH`. Use an
existing environment and install nothing. Another torch or Triton version is acceptable if `torch.mm` has `out_dtype`;
`env.txt` records it.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-hy41-17abc-r2-20261225
git worktree add --detach <WT> FETCH_HEAD
cd <WT>
CUDA_HOME=<CUDA toolkit> MAX_JOBS=<cores> CUDA_VISIBLE_DEVICES=0 \
  bash h100-handoff/hy41-17abc-r2-20261225/run.sh <OUT> <python>
```

`<OUT>` must be empty and outside the checkout. The script builds the extension inside `<WT>`, so build on the GPU
node: `setup.py` targets the GPU it can see.

## Pass / fail

`summary.txt` ends with `RESULT PASS` or `RESULT FAIL`. PASS needs all of these:

- Every test passes and none is skipped. B200 counts:

  | Test file | Passed |
  |---|---|
  | `tests/ops/moe/test_hy41_latent_proj.py` | 38 |
  | `tests/ops/moe/test_hy41_route_plan.py` | 138 |
  | `tests/ops/moe/test_route_plan.py` (DeepSeek Top-6 regression) | 133 |
  | `tests/distributed/ep/test_ep_plan.py` | 48 |

- `batch_probe.txt` ends with `ROWS EQUAL`. It counts PyTorch's default backend; the `cublaslt` lines are reported only.
- The benchmarks finish. Their times are reported, not gated.

Not gated: `fallback_probe.txt`.

If cuBLAS changes a row, `test_rows_keep_their_bytes_at_every_batch_size` and `test_rows_do_not_depend_on_the_batch`
fail for that one reason. `batch_probe.txt` lists the sizes.

## B200 reference

torch 2.13.0+cu130. Time in µs, and as a multiple of what vLLM runs (`mm`, and `addmm_` for the merge).

| Rows | down | up + shared | up weight gradient |
|---|---|---|---|
| 1 | 9.7 (0.99x) | 11.2 (1.06x) | 9.6 (0.98x) |
| 1024 | 13.7 (0.98x) | 25.6 (1.84x) | 13.4 (1.01x) |
| 4096 | 32.2 (1.00x) | 77.4 (2.39x) | 29.8 (1.01x) |
| 16384 | 100.6 (1.01x) | 261.6 (2.65x) | 99.6 (1.00x) |

Bytes are not compared between B200 and H100.

## Rules

- Use a detached worktree. Change no file, test or bound.
- **One bounded rerun:** if the run dies before its first test (import error, CUDA init, lost node), it may be rerun
  once. Keep the first attempt in `not-green-attempts/`. A failure inside a test is a result, not a reason to rerun.
- Push only the results branch. No PR, no comment.
- `run.sh` replaces paths, the user name, the host name and GPU ids in its output. Check again before pushing:
  cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and email.
- `git commit -s`, no AI lines.

## Return

Branch `handoff/h100-hy41-17abc-r2-results-20261225` on the fork, from this branch, with the whole `<OUT>` folder as
`h100-handoff/hy41-17abc-r2-20261225/results/`.
