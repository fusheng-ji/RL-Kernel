# H100 handoff: Hy4.1-flash 17a, 17b, 17c, 1 H100 (2026-12-25)

RFC RL-Align/RL-Kernel#1408, row 17. H100 has not run any of this code.

| Slice | What | Files |
|---|---|---|
| 17a | latent projections 3072 ↔ 1536, with the shared expert merged into the up-projection | `rl_engine/kernels/ops/cuda/moe/hy41_latent_proj.py` (Triton) |
| 17b, 17c | Top-16 route plan, slot-ordered FP32 combine, backward | `rl_engine/kernels/ops/cuda/moe/hy41_route_plan.py`, `csrc/cuda/moe/k31_moe_combine.cu` |

Code: `c48fdeb527f2d202a3c1865230ab3b168f512130`. This branch adds only this folder on top of it.

## The question for H100

17a uses two tile shapes, a narrow one for small outputs and a wide one for large outputs. A row keeps its bytes
across batch sizes only if both give the same bytes. **On B200 they do. On H100 it is unknown**, because Triton uses
other tensor-core instructions there.

If they differ, that is a useful result, not a broken run. We then keep one tile on H100. Change nothing, and return
the logs.

## Run

One H100, 8 or more CPU cores, 64 GB of memory. Estimated 15 to 30 minutes, most of it the build. On B200 the same
steps take about 5 minutes with 48 cores. **Time cap: 1 hour.** Stop at the cap and return what exists.

Environment: torch 2.13 with CUDA 13, Triton 3.7.1, a CUDA toolkit with `nvcc`, and `ninja` on `PATH`. Use an
existing environment and install nothing. Another torch or Triton version is acceptable; `env.txt` records it.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-hy41-17abc-20261225
git worktree add --detach <WT> FETCH_HEAD
cd <WT>
CUDA_HOME=<CUDA toolkit> MAX_JOBS=<cores> CUDA_VISIBLE_DEVICES=0 \
  bash h100-handoff/hy41-17abc-20261225/run.sh <OUT> <python>
```

`<OUT>` must be empty and outside the checkout. The script builds the extension inside `<WT>`, so build on the GPU
node: `setup.py` targets the GPU it can see.

## Pass / fail

`summary.txt` ends with `RESULT PASS` or `RESULT FAIL`. PASS needs all of these:

- Every test passes and none is skipped. B200 counts:

  | Test file | Passed |
  |---|---|
  | `tests/ops/moe/test_hy41_latent_proj.py` | 37 |
  | `tests/ops/moe/test_hy41_route_plan.py` | 138 |
  | `tests/ops/moe/test_route_plan.py` (DeepSeek Top-6 regression) | 133 |
  | `tests/distributed/ep/test_ep_plan.py` | 48 |

- `tile_probe.txt` ends with `TILES EQUAL`.
- The benchmarks finish. Their times are reported, not gated.

If the tiles differ, `test_both_tiles_give_the_same_bytes`, `test_rows_do_not_depend_on_the_batch` and
`test_rows_keep_their_bytes_across_the_tile_switch` can fail for that one reason. `tile_probe.txt` shows for which
products and row counts.

## B200 reference

torch 2.13.0+cu130, Triton 3.7.1. Time in µs, and as a multiple of native PyTorch (cuBLAS).

| Rows | down | up + shared | up weight gradient |
|---|---|---|---|
| 1 | 22.5 (2.36x) | 15.8 (1.64x) | 9.6 (0.99x) |
| 1024 | 21.6 (1.58x) | 19.7 (1.45x) | 15.8 (1.15x) |
| 4096 | 50.1 (1.64x) | 52.1 (1.67x) | 36.2 (1.27x) |
| 16384 | 138.3 (1.36x) | 179.0 (1.79x) | 117.6 (1.16x) |

The switch to the wide tile (1024 rows at width 3072) was chosen on B200. `sweep_17a.txt` tells whether it also fits
H100. Bytes are not compared between B200 and H100.

## Rules

- Use a detached worktree. Change no file, test or bound.
- **One bounded rerun:** if the run dies before its first test (import error, CUDA init, lost node), it may be rerun
  once. Keep the first attempt in `not-green-attempts/`. A failure inside a test is a result, not a reason to rerun.
- Push only the results branch. No PR, no comment.
- `run.sh` replaces paths, the user name, the host name and GPU ids in its output. Check again before pushing:
  cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and email.
- `git commit -s`, no AI lines.

## Return

Branch `handoff/h100-hy41-17abc-results-20261225` on the fork, from this branch, with the whole `<OUT>` folder as
`h100-handoff/hy41-17abc-20261225/results/`.
