# H100 handoff: #663 follow-up, H3 output selection with the PyTorch reference (2026-11-28)

## Why

RL-Align/RL-Kernel#663 adds a Triton `index_select` and binds it to the MiniMax-H3 video and audio output
selection. Its follow-up, commit `cfa3ad8f3` (the parent of this branch's README commit), binds the PyTorch
reference (`NativeIndexSelectOp`) for H3 instead and registers Triton on NVIDIA CUDA only. The B200 evidence is
in. This round repeats it on Hopper: the tests, the checker, the example, and #663's benchmark at the H3 shapes,
with PyTorch vs Triton on an idle GPU. The B200 node was shared, and its backward timings were noisy.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **I1** | GPU tests (operator, registry, dispatch, validation inputs, H3 packed / full-model) | 2 H100, one node | 15 min |
| **I2** | `check_operator.py`, FP32 / FP16 / BF16 at widths 32 and 96, and the example | 1 H100 | 5 min |
| **I3** | #663's benchmark at the H3 shapes, **twice** (run1, run2), and its report | 1 idle H100 | 15 min |

Paths are placeholders, as in the earlier H3 rounds:
- `<REPO>`: a clone of the fork; `<W>`: the worktree below; `<OUT>`: where results are written;
- `<E>`: the environment of the earlier H3 rounds (torch 2.13.0+cu130 or 2.14.0+cu130, triton; say which);
- `<PROVIDER>`: the Diffusers checkout at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean, on `PYTHONPATH` as in the earlier rounds.

## Rules (unchanged)

- **Clean tree.** Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- **Check `_C`.** `rl_engine._C.__file__` must be inside `<W>`.
- **Idle hardware.** I3 needs an idle H100 (nothing else on the GPU); record `nvidia-smi` at the start of each task.
- **Report failures as they are**, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing into a shared environment.
- **Push only the results branch.** No PR, no comment. Redact cluster, job, node, user, environment name, paths and email (hosts become `node-a`). `git add -f` the logs. Commit with `git commit -s`, no AI attribution lines.

## Code

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-index-select-followup-20261128
git worktree add --detach <W> FETCH_HEAD~1      # = cfa3ad8f3, the code under test
cd <W> && git log -1 --format='%H %s'            # must print cfa3ad8f3...
mkdir -p <OUT>/I1 <OUT>/I2 <OUT>/I3
MAX_JOBS=32 python setup.py build_ext --inplace  # the same build as on B200 (no strict flags needed)
python -c "import torch, triton; from rl_engine.backends.extension import _C; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), _C.__file__)" > <OUT>/env.txt
```

## I1: tests (2 GPUs)

```bash
python -m pytest -q -p no:cacheprovider -rs \
  tests/ops/embedding/test_index_select.py tests/benchmarks/test_index_select_benchmark.py \
  tests/runtime/test_dispatch.py tests/runtime/test_kernel_registry.py \
  tests/validation/operators/test_operator_inputs.py \
  tests/models/minimax_h3/test_h3_packed_forward.py tests/models/minimax_h3/test_h3_full_model.py \
  > <OUT>/I1/tests.log 2>&1
```

## I2: checker and example (1 GPU)

```bash
for dt in fp32 fp16 bf16; do for w in 32 96; do
  python tools/validation/operators/check_operator.py --op index_select --candidate triton --device cuda \
    --dtype $dt --select-shape 2 17 $w --select-dim 1 --check-grad --grad-mode random >> <OUT>/I2/check.log 2>&1
  echo "check $dt w$w exit=$?" >> <OUT>/I2/summary.txt
done; done
python examples/models/minimax_h3/packed_index_select.py > <OUT>/I2/example.log 2>&1
```

## I3: benchmark, twice (1 idle GPU)

```bash
for r in run1 run2; do
  nvidia-smi > <OUT>/I3/$r-nvidia-smi.txt
  python benchmarks/operators/embedding/benchmark_index_select.py \
    --shapes 1x129x32 1x129x96 1x38734x32 1x38734x96 --dim 1 --dtype float32 --warmup 10 --samples 100 \
    --output <OUT>/I3/$r.json > <OUT>/I3/$r.log 2>&1
  python benchmarks/operators/embedding/report_index_select.py <OUT>/I3/$r.json --output-dir <OUT>/I3/$r-report >> <OUT>/I3/$r.log 2>&1
done
```

## Expected

- I1: all pass, none skipped (B200: 299 passed, 0 skipped). A skip or failure is reported as it is.
- I2: all 6 checks exit 0 with max abs error 0 for output and input gradient; the example prints `backend=TritonIndexSelectOp`.
- I3: for contiguous `x` and `grad_y`, PyTorch is faster than Triton in forward and in forward + backward at every shape
  (B200 forward, PyTorch / Triton µs: 25.2 / 46.7, 24.6 / 45.4, 32.3 / 45.8, 32.7 / 47.1), and peak memory is equal
  (21.278 MiB at 1 × 38734 × 96). If run1 and run2 differ by more than 20 % in a cell, say so; do not rerun until it agrees.

## B200 reference (2026-11-27, 2 × B200, shared node)

| Shape | Forward: PyTorch / Triton | Forward + backward: PyTorch / Triton | Peak MiB: PyTorch / Triton |
|---|---:|---:|---:|
| 1 × 129 × 32 | 25.2 / 46.7 | 506.7 / 740.5 | 0.024 / 0.024 |
| 1 × 129 × 96 | 24.6 / 45.4 | 77.3 / 730.9 | 0.071 / 0.071 |
| 1 × 38734 × 32 | 32.3 / 45.8 | 550.4 / 730.0 | 7.093 / 7.093 |
| 1 × 38734 × 96 | 32.7 / 47.1 | 84.2 / 727.7 | 21.278 / 21.278 |

The PyTorch backward cells are about 80 µs in some runs and 500–550 µs in others, so the B200 backward column is noise-limited.

## Return

Branch `handoff/h100-index-select-followup-results-20261128` on the fork: `I1/`, `I2/`, `I3/` (logs, both JSONs and
both reports), `env.txt`, the `nvidia-smi` files, and `not-green-attempts/` if any, redacted as above.
