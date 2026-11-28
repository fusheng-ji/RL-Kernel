# H100 results: #663 follow-up, index_select I1–I3 (handoff index-select-followup-20261128)

Code under test: `cfa3ad8f3`, the parent of the handoff head `ed91489ec` (head checked with `git ls-remote`). Detached worktree; `git status --porcelain --untracked-files=no` is empty before and after (`status-before.txt`, `status-after.txt`). Built with `MAX_JOBS=32 python setup.py build_ext --inplace` and no strict flags (`build.log`, `build_exit=0`). The environment is the one of the earlier H3 rounds, **torch 2.13.0+cu130**, triton 3.7.1, with the Diffusers provider at `f53d5520` on `PYTHONPATH`. `rl_engine._C.__file__` is inside the worktree (`env.txt`).

Hardware: one H100 node. All three tasks ran in one Slurm step that held **all 4 GPUs of the node**, so no other GPU task could run on the node. I1 used GPUs 0 and 1; I2 and I3 used GPU 0. No other step of the allocation ran at the same time. `nvidia-smi` was recorded at the start and before each task (`nvidia-smi-start.txt`, `I1/nvidia-smi.txt`, `I2/nvidia-smi.txt`, `I3/run{1,2}-nvidia-smi.txt`). Before each I3 run, all 4 GPUs showed 0 MiB used and no compute process (`I3/idle-check.txt`). Times are UTC: 2026-11-28, 17:43–17:48Z.

| Task | Result | vs README Expected |
|---|---|---|
| I1 tests (2 GPUs) | **299 passed, 0 skipped** in 113 s (`I1/tests.log`) | as expected (B200: 299 passed, 0 skipped) |
| I2 checker ×6 + example (1 GPU) | all 6 `check_operator.py` runs exit 0. FP32, FP16 and BF16 at widths 32 and 96 all have `max_abs=0` for the output and for the input gradient. Example: exit 0, `backend=TritonIndexSelectOp` (`I2/summary.txt`, `check.log`, `example.log`) | as expected |
| I3 benchmark, run1 and run2 (1 idle GPU) | both benchmark and report exit 0 | PyTorch is faster and peak memory is equal, as expected; **many cells differ by more than 20 % between run1 and run2** (see below) |

## I3: contiguous `x` and `grad_y`

Median wall / device-event time in µs, from `I3/run{1,2}-report/summary.md`.

| Shape | run | Forward PyTorch / Triton | Forward + backward PyTorch / Triton | Peak MiB PyTorch / Triton |
|---|---|---|---|---|
| 1 × 129 × 32 | run1 | 33.7 / 74.4 (20.5 / 60.7) | 169.3 / 383.7 (154.0 / 359.9) | 0.024 / 0.024 |
| | run2 | 33.1 / 74.9 (20.0 / 61.0) | 164.8 / 465.5 (149.9 / 441.6) | 0.024 / 0.024 |
| 1 × 129 × 96 | run1 | 33.9 / 87.0 (21.0 / 71.6) | 123.0 / 269.6 (108.6 / 251.0) | 0.071 / 0.071 |
| | run2 | 36.7 / 82.5 (22.7 / 68.0) | 168.5 / 388.2 (153.4 / 371.1) | 0.071 / 0.071 |
| 1 × 38734 × 32 | run1 | 40.4 / 73.7 (26.6 / 60.0) | 123.6 / 236.5 (109.6 / 221.2) | 7.093 / 7.093 |
| | run2 | 39.0 / 74.2 (25.8 / 60.5) | 123.1 / 239.1 (108.7 / 224.3) | 7.093 / 7.093 |
| 1 × 38734 × 96 | run1 | 38.9 / 75.9 (25.8 / 61.9) | 155.9 / 316.0 (141.1 / 300.0) | 21.278 / 21.278 |
| | run2 | 38.8 / 76.3 (25.7 / 62.7) | 132.7 / 278.2 (118.5 / 261.2) | 21.278 / 21.278 |

In every row, in both runs, and in both wall and device time, PyTorch is faster than Triton in the forward pass and in forward + backward. Peak memory is the same for PyTorch and Triton, and the values match the B200 reference (21.278 MiB at 1 × 38734 × 96). The numeric checks in the benchmark JSONs all show 0 forward bit mismatches, 0 gradient failures and gradient max abs error 0.

## I3: run1 vs run2, cells that differ by more than 20 %

The difference is counted relative to the smaller of the two values, separately for wall and device time, over every cell of the report (all layouts, PyTorch, PyTorch deterministic and Triton). 72 of these comparisons exceed 20 %. Per shape:
- **Forward with contiguous `x`: no cell over 20 % at any shape.**
- **1 × 129 × 32:**
  - Triton backward (`grad_y` C +27 % / +31 %, S +69 % / +77 %);
  - PyTorch backward S (+21 % / +24 %);
  - forward + backward: Triton C·C (+21 % / +23 %), C·S (+44 % / +46 %), S·C (+41 % / +44 %), S·S (+48 % / +51 %); PyTorch S·C and S·S (+24 % to +30 %); PyTorch deterministic S·C and S·S (+38 % to +42 %).
- **1 × 129 × 96:**
  - all backward cells of all three implementations (+59 % to +87 %);
  - forward + backward C·C and C·S of all three (+37 % to +65 %), S·C PyTorch deterministic (+37 % / +39 %), S·S PyTorch deterministic and Triton (+40 % to +47 %), S·S PyTorch device (+20 %);
  - forward with strided `x`: PyTorch (−31 % / −35 %) and PyTorch deterministic (−17 % / −20 %).
- **1 × 38734 × 32: none.**
- **1 × 38734 × 96:**
  - backward: PyTorch C (−20 % / −23 %) and S (−24 % / −28 %), PyTorch deterministic S (−23 % / −24 %), Triton C device (−17 %);
  - forward + backward: PyTorch and PyTorch deterministic C·S (−21 % to −25 %), PyTorch S·C device (−17 %), PyTorch S·S (+21 % / +22 %);
  - forward with strided `x`: PyTorch device (−18 %).

Percentages are run2 against run1, wall / device. A cell is listed when the larger value exceeds the smaller by more than 20 %, which is why some changes of −17 % to −20 % appear; the full list is in the two `summary.md` files and JSONs. Not rerun, as the README asks. The GPU and the node were idle in both runs, and the two runs started 15 s apart.

Note: the plots in `run2-report/` are named `run1-*.png`, as the report script wrote them. They are run2's plots, referenced from `run2-report/summary.md`. Nothing was renamed.

## Files

`env.txt`, `build.log`, `status-{before,after}.txt`, `nvidia-smi-start.txt`, `I1/` (`tests.log`, `exit.txt`, `nvidia-smi.txt`), `I2/` (`check.log`, `summary.txt`, `example.log`, `nvidia-smi.txt`), `I3/` (`run{1,2}.log`, `run{1,2}.json`, `run{1,2}-report/`, `run{1,2}-nvidia-smi.txt`, `idle-check.txt`). There is no `not-green-attempts/`: nothing failed. Paths, user and environment name are redacted.
