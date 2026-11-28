# H100 handoff: #656 MM-RoPE (`h3_mm_rope_3axis_partial`) on Hopper (2026-11-28)

## Why

RL-Align/RL-Kernel#656 (author Jungle430) adds the H3 partial multimodal RoPE (Native and Triton) and binds `rope_q`
/ `rope_k` of the block replay through the registry. Its evidence is from A40, and we reran it on B200. The H3
strict path targets Hopper, so this round runs the same checks on H100. The code under test is the PR head
`57c8127c`, the parent of this branch's README commit. It is compared with its base `test-h3` `60c6aaf9`.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **R1** | head: the PR's tests plus the shared H3 test set, real block-0 weights | 2 H100, one node | 40 min |
| **R2** | base `60c6aaf9`: the same shared test set | the same 2 H100 | 40 min |
| **R3** | head: the PR's benchmark (16 cases) | 1 idle H100 | 15 min |

Paths are placeholders, as in the earlier H3 rounds:
- `<REPO>`: a clone of the fork; `<WH>` / `<WB>`: the head and base worktrees below; `<OUT>`: where results are written;
- `<E>`: the environment of the earlier H3 rounds (torch 2.13.0+cu130 or 2.14.0+cu130, triton; say which);
- `<WEIGHTS>`: the directory with the pinned block-0 tensors (`RL_KERNEL_H3_WEIGHTS`, as in the earlier H3 rounds);
- `<PROVIDER>`: the Diffusers checkout at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean, on `PYTHONPATH` as in the earlier rounds.

## Rules (unchanged)

- **Clean trees.** Detached worktrees; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- **Check `_C`.** In each run `rl_engine._C.__file__` must be inside that run's worktree (build each worktree separately).
- **Idle hardware.** R3 needs an idle H100 (nothing else on the GPU); record `nvidia-smi` at the start of each task.
- **Report failures as they are**, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing into a shared environment.
- **Push only the results branch.** No PR, no comment. Redact cluster, job, node, user, environment name, paths and email (hosts become `node-a`). `git add -f` the logs. Commit with `git commit -s`, no AI attribution lines.

## Code

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-pr656-mm-rope-20261128
git worktree add --detach <WH> FETCH_HEAD~1     # = 57c8127c, #656's head
git fetch https://github.com/RL-Align/RL-Kernel.git test-h3
git worktree add --detach <WB> 60c6aaf94b95976ad45ca9b30da8d0544d72d442
mkdir -p <OUT>/R1 <OUT>/R2 <OUT>/R3
for w in <WH> <WB>; do
  (cd $w && git log -1 --format='%H %s' && RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace)
done
```

The heads must print `57c8127c...` and `60c6aaf9...`. In each worktree, record the environment:

```bash
python -c "import torch, triton; from rl_engine.backends.extension import _C; from rl_engine.backends.cuda.attention import h3_full_attention as fa; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), torch.cuda.device_count(), _C.__file__); print(fa._extension().h3_attention_build_info())"
```

Save it as `<OUT>/R1/env.txt` (head) and `<OUT>/R2/env.txt` (base). The build info must say `profile: h3-cuda-strict-v1`.

## R1 / R2: tests (2 GPUs, `RL_KERNEL_H3_WEIGHTS=<WEIGHTS>`)

```bash
SHARED="tests/models/minimax_h3 tests/runtime/test_dispatch.py tests/runtime/test_kernel_registry.py tests/validation/operators tests/ops/rope/test_rope.py"
cd <WH> && python -m pytest -v -p no:cacheprovider -rfs tests/ops/rope/test_h3_mm_rope.py tests/benchmarks/test_h3_mm_rope_benchmark.py $SHARED > <OUT>/R1/tests.txt 2>&1
cd <WB> && python -m pytest -v -p no:cacheprovider -rfs $SHARED > <OUT>/R2/tests.txt 2>&1
```

## R3: benchmark (1 idle GPU, head)

```bash
cd <WH>
nvidia-smi > <OUT>/R3/nvidia-smi.txt
python benchmarks/models/benchmark_h3_mm_rope.py --output-dir <OUT>/R3/bench > <OUT>/R3/bench.log 2>&1
```

## Expected

- R1 and R2 fail the same tests, if any; the head fails no test that passes on the base. On H100 the SM90 GEMM
  rows run, so `test_h3_one_block.py` should have no skip (B200 skipped 1 for the GEMM rows). Report every failure and skip.
- R1: `test_h3_mm_rope.py`, `test_h3_mm_rope_benchmark.py` and `test_h3_operator_trace.py` all pass; `test_block_forward[tiny]`,
  `test_block_forward[small]` and `test_block_backward` pass. The A40 runs failed these three at `norm1`; on B200 they pass.
  If they fail on H100, keep the log and say at which node.
- R3: "Model-boundary acceptance passed" in all 16 cases. The unrounded diagnostic outliers are reported, not gated.

## B200 reference (2026-11-28, 2 × B200, strict build, block-0 weights)

- Head: 3 failed, 2567 passed, 150 skipped. Base: 3 failed, 2458 passed, 150 skipped. The same 3 failures on both:
  `test_h3_token_refiner.py::test_nodes_accuracy_repeat_batch_and_isolated[1-257]`,
  `test_h3_projection_runner.py::test_cpu_refusal_preserves_provenance`,
  `test_ws1_candidate_evidence.py::test_ws1_cuda_and_triton_candidate_runtime_provenance`.
- `test_h3_mm_rope.py` 87 passed, `test_h3_mm_rope_benchmark.py` 14, `test_h3_operator_trace.py` 32, `test_h3_one_block.py` 26 + 1 skipped.
- Benchmark: acceptance passed in 16 / 16. One unrounded forward outlier at BF16 `[1,73426,56,128]`. Forward + backward, provider /
  Triton µs: 3858.6 / 1164.5 at BF16 `[1,73426,14,128]`, 14852.0 / 4335.8 at BF16 `[1,73426,56,128]`, 718.2 / 617.7 at BF16 `[1,264,14,128]`.

## Return

Branch `handoff/h100-pr656-mm-rope-results-20261128` on the fork: `R1/`, `R2/`, `R3/` (logs, `bench/report.md`,
`bench/results.json`), the `env.txt` and `nvidia-smi` files, and `not-green-attempts/` if any, redacted as above.
