# H100 handoff: MM-RoPE row in the grid block (2026-11-29)

## Why

One commit on `test-h3` `e00224286`: the grid block `h3_tp.run_tp_block_rows` (the block the grid actor and both
rollouts run) rotates Q and K with the `h3_mm_rope_3axis_partial` row (#656) instead of the Diffusers rotation. The
forward bytes are unchanged; the input gradient is rounded once from FP32, so training gradients change. B200 is done
(G5, G6, model rows, tests). This round checks the training step on Hopper.

The code under test is `6ff9e7b1f90e9249ce0f8afb5ca387f597dacf81`, the parent of this branch's README commit.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **R1** | GPU tests: `tests/models/minimax_h3`, `tests/ops/rope` | 4 H100, node-a | 40 min |
| **R2** | G5: TP4 x CP2 + SP training step, six rows | 2 x 4 H100 | 1 h |

Placeholders as in the earlier H3 rounds: `<REPO>`, `<W>` (the worktree below), `<OUT>`, `<E>` (the environment of
the chain round, torch 2.13.0+cu130; say which), `<WEIGHTS>`, `<CKPT>`, `<PROVIDER>` (Diffusers at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, on `PYTHONPATH`).

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- `rl_engine._C.__file__` must be inside `<W>` (build on an H100 node).
- Export no NCCL variable.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs and email (hosts become `node-a` / `node-b`). `git add -f` the logs. `git commit -s`, no AI lines.

## Code

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-grid-rope-20261129
git worktree add --detach <W> FETCH_HEAD~1     # = 6ff9e7b1f
cd <W> && git log -1 --format='%H %s'
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace
python -c "import torch, triton; from rl_engine.backends.extension import _C; from rl_engine.backends.cuda.attention import h3_full_attention as fa; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), torch.cuda.device_count(), _C.__file__); print(fa._extension().h3_attention_build_info())" > <OUT>/env.txt
```

The build info must say `profile: h3-cuda-strict-v1`.

## R1: tests (4 GPUs of one node, `RL_KERNEL_H3_WEIGHTS=<WEIGHTS>`)

```bash
mkdir -p <OUT>/R1 && cd <W> && python -m pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3 tests/ops/rope > <OUT>/R1/tests.txt 2>&1
```

## R2: G5 (8 ranks, 4 per node, ranks contiguous per node; one `--out` each)

```bash
g5="srun --ntasks=8 python tools/validation/models/h3_grid_train_step.py --checkpoint <CKPT> --tp 4 --cp 2 --sp --provider-boundaries --refiner-lora --repeat --passes 3 --optimizer-steps 2"
$g5 --cp-mode ring --size 928
$g5 --cp-mode ulysses --size 928
$g5 --cp-mode ring --size 928 --lora-b-zero
$g5 --cp-mode ring --size 928 --max-norm 1e-3
$g5 --cp-mode ring --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:2    # control: fails on rank 2 only
$g5 --cp-mode ring --size recipe
```

## Expected

- **R1:** fails nothing beyond the chain round's H100 failures in these directories (`test_h3_qwen3vl_layer50.py`:
  1 failed, 1 setup error, `rope_parameters` missing in that transformers). `test_h3_parallel.py` (with the new
  `test_grid_block_runs_the_qk_norm_and_rope_rows_it_reports`), `test_h3_mm_rope.py`, `test_h3_grid_actor.py` and
  `test_h3_pipeline.py` pass.
- **R2:** `pass` and `every_canonical_tensor_is_held` true on 8 ranks for five rows (with the repeat); the control
  fails on rank 2 only. In each report, `kernels.rope` is `...TritonH3MMRoPEOp` and `kernels.qk_norm` is
  `...H3QKRMSNormCudaOp`. Record the canonical and grid step seconds.
- Anything not bitwise: keep the report, change no code, note the first drift.

## B200 reference (2026-11-29, `6ff9e7b1f`, 8 x B200)

- GPU tests (minimax_h3, registry, dispatch, operator validation, ops/rope, index_select, benchmark tests): 2967
  passed, 3 failed, 82 skipped; the base `e00224286` fails the same 3.
- G5, the six rows above: five pass on 8/8 ranks, the control fails on rank 2 only.
- G6 R/R, 8 steps: every step bitwise; 444.3 s per step vs 446.3 s before.

## Return

Branch `handoff/h100-h3-grid-rope-results-20261129` on the fork: `R1/`, `R2/<row>/` (logs, every `report.json`),
`env.txt`, `nvidia-smi` at the start of each task, and `not-green-attempts/` if any, redacted as above.
